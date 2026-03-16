#!/usr/bin/env python3
"""
Streaming anomaly-detection daemon.

Architecture
~~~~~~~~~~~~
Three threads coordinated by ``queue.Queue`` instances:

1. **Collector** – every COLLECTION_INTERVAL_SEC, queries the EPICS archiver
   for new PV data and merges it into a 24-hour rolling context buffer.
2. **Inference** – when the context is updated, runs the GRU one-class model
   to produce an anomaly score for the current 24-hour window.
3. **ResultsWriter** – appends scored results to a daily JSONL file.

On startup the daemon loads an existing ``context.npz`` (produced by
:mod:`jobs.bootstrap_context`).  If no context exists it will attempt to
bootstrap automatically.

Usage::

    # 1. Bootstrap context (one-time or after long downtime)
    python -m jobs.bootstrap_context

    # 2. Start daemon
    python -m jobs.streaming_job

    # Or do both at once (auto-bootstrap if context missing):
    python -m jobs.streaming_job --auto-bootstrap
"""

import logging
import math
import queue
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from utils.daq import get_pv, _merge_archiver_responses
from models.oneclass_gru import PV_NAMES, load_model, compute_anomaly_scores
from jobs.streaming_config import (
    MODEL_PATH,
    CONTEXT_FILE,
    STREAMING_DIR,
    COLLECTION_INTERVAL_SEC,
    ARCHIVER_QUERY_WINDOW_SEC,
    CONTEXT_HOURS,
    CONTEXT_SAVE_INTERVAL_SEC,
    STEP_SEC,
    SEQ_LEN,
)
from jobs.bootstrap_context import (
    fetch_context,
    save_context,
    load_context,
    _parse_archiver_points,
)
from jobs.results_writer import ResultsWriter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-18s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("streaming")

# ── Shared state (protected by a Lock) ────────────────────────────────────────

_ctx_lock = threading.Lock()
_context: dict | None = None          # {t_sec, X, pv_names, last_update}


def _get_context() -> dict | None:
    with _ctx_lock:
        if _context is None:
            return None
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in _context.items()}


def _set_context(ctx: dict):
    global _context
    with _ctx_lock:
        _context = ctx


# ── Collector thread ──────────────────────────────────────────────────────────

def _collector_loop(stop_event: threading.Event, inference_queue: queue.Queue):
    """
    Periodically query the archiver and push new data into the rolling context.
    When the context changes, enqueue an inference request.
    """
    last_context_save = time.monotonic()

    while not stop_event.is_set():
        cycle_start = time.monotonic()
        try:
            now = datetime.now(tz=timezone.utc)
            query_start = now - timedelta(seconds=ARCHIVER_QUERY_WINDOW_SEC)

            # Fetch fresh points for each PV
            new_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for pv_name in PV_NAMES:
                data, status = get_pv(pv_name, start=query_start, end=now, verbose=False)
                if status != 200 or not data:
                    continue
                t_sec, vals = _parse_archiver_points(data)
                if len(t_sec) > 0:
                    new_series[pv_name] = (t_sec, vals)

            if not new_series:
                log.debug("Collector: no new data this cycle")
            else:
                _merge_into_context(new_series)

                # Trigger inference
                try:
                    inference_queue.put_nowait(True)
                except queue.Full:
                    pass  # inference is already pending

            # Periodically persist context to disk
            if time.monotonic() - last_context_save > CONTEXT_SAVE_INTERVAL_SEC:
                ctx = _get_context()
                if ctx is not None:
                    try:
                        save_context(ctx)
                        last_context_save = time.monotonic()
                        log.info("Context snapshot saved to disk")
                    except Exception:
                        log.exception("Failed to save context snapshot")

        except Exception:
            log.exception("Collector cycle error")

        # Sleep for remainder of interval
        elapsed = time.monotonic() - cycle_start
        sleep_time = max(0, COLLECTION_INTERVAL_SEC - elapsed)
        stop_event.wait(sleep_time)

    log.info("Collector thread exiting")


def _merge_into_context(new_series: dict[str, tuple[np.ndarray, np.ndarray]]):
    """
    Merge newly fetched raw points into the rolling hourly-aligned context.

    Strategy: Keep the old hourly-aligned grid, fill in the most recent hour
    from new raw data, slide off the oldest hour if we have enough data.
    This avoids losing old data due to grid misalignment.
    """
    ctx = _get_context()
    if ctx is None:
        log.warning("No context loaded — skipping merge")
        return

    pv_names = ctx["pv_names"]
    old_t = ctx["t_sec"]
    old_X = ctx["X"]
    now_epoch = datetime.now(tz=timezone.utc).timestamp()

    # If we have no old data, can't merge
    if len(old_t) == 0:
        log.debug("Context empty, skipping merge")
        return

    # Identify the latest hourly grid point in the old context
    latest_old_hour = old_t[-1]  # Last (most recent) timestamp

    # Compute what the current "full hour" is
    current_full_hour = (now_epoch // STEP_SEC) * STEP_SEC

    # If we can potentially add a new hour, do so
    if current_full_hour > latest_old_hour:
        # Try to fill the new hour from fresh raw data
        new_grid = np.concatenate([old_t, [current_full_hour]])
        n_pvs = len(pv_names)
        X_new = np.full((len(new_grid), n_pvs), np.nan, dtype=np.float32)

        # Copy old data
        X_new[:-1] = old_X

        # Try to fill the newest hour from raw data
        for col, pv_name in enumerate(pv_names):
            if pv_name in new_series:
                raw_t, raw_v = new_series[pv_name]
                if len(raw_t) > 0:
                    # Find nearest raw point to the new hour
                    idx_raw = np.searchsorted(raw_t, current_full_hour, side="right") - 1
                    idx_raw = np.clip(idx_raw, 0, len(raw_t) - 1)
                    # Only use if close enough (within 1 hour)
                    if np.abs(raw_t[idx_raw] - current_full_hour) < STEP_SEC:
                        X_new[-1, col] = raw_v[idx_raw]

        # Keep only if the new hour has data for all PVs
        if np.all(np.isfinite(X_new[-1])):
            # We have a complete new hour — use it and slide if needed
            if len(new_grid) > SEQ_LEN:
                grid = new_grid[-SEQ_LEN:]
                X_new = X_new[-SEQ_LEN:]
            else:
                grid = new_grid
        else:
            # New hour incomplete — keep old data as-is
            log.debug("New hour incomplete (missing PV data)")
            grid = old_t
            X_new = old_X
    else:
        # Same hour as before — update in-place with new raw data if available
        grid = old_t
        X_new = old_X.copy()

        for col, pv_name in enumerate(pv_names):
            if pv_name in new_series:
                raw_t, raw_v = new_series[pv_name]
                if len(raw_t) > 0:
                    # Update the most recent hour if we have fresher data
                    idx_raw = np.searchsorted(raw_t, latest_old_hour, side="right") - 1
                    idx_raw = np.clip(idx_raw, 0, len(raw_t) - 1)
                    if np.abs(raw_t[idx_raw] - latest_old_hour) < STEP_SEC:
                        X_new[-1, col] = raw_v[idx_raw]

    _set_context({
        "t_sec": grid,
        "X": X_new,
        "pv_names": pv_names,
        "last_update": now_epoch,
    })


# ── Inference thread ──────────────────────────────────────────────────────────

def _inference_loop(
    stop_event: threading.Event,
    inference_queue: queue.Queue,
    writer: ResultsWriter,
    model,
    meta: dict,
    noise_std: float = 0.0,
    threshold_warning: float = 0.5,
    threshold_anomaly: float = 1.0,
):
    """
    Wait for a trigger from the collector, run inference on the current
    context, and push the result to the writer.

    Args:
        noise_std: Standard deviation of Gaussian noise added to the
            *normalised* input before inference (0 = disabled).  A value of
            1.0 corresponds to noise with the same scale as one training
            standard deviation, which is a strong perturbation.
        threshold_warning: Calibrated warning threshold from training.
        threshold_anomaly: Calibrated anomaly threshold from training.
    """
    norm_mean = meta["norm_mean"]
    norm_std = meta["norm_std"]
    device = "cpu"
    if noise_std > 0.0:
        log.warning("Noise injection ENABLED: std=%.4f (normalised units)", noise_std)

    while not stop_event.is_set():
        try:
            inference_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        # Drain any duplicate triggers (we only need to run once per batch)
        while not inference_queue.empty():
            try:
                inference_queue.get_nowait()
            except queue.Empty:
                break

        ctx = _get_context()
        if ctx is None:
            continue

        X = ctx["X"]
        t_sec = ctx["t_sec"]
        pv_names = ctx["pv_names"]
        n_steps = X.shape[0]

        if n_steps < SEQ_LEN:
            log.info(
                "Inference: only %d/%d steps — waiting for full window",
                n_steps, SEQ_LEN,
            )
            has_full_window = False
            # Run anyway with what we have if we have at least 4 steps
            if n_steps < 4:
                continue
        else:
            has_full_window = True

        try:
            # ─── MASKING LOGIC (matches analyze_day.py) ──────────────────────
            # 1. Treat anything < 200V as Machine Off (NaN)
            X_masked = X.copy()
            X_masked[X_masked < 200.0] = np.nan

            # 2. Forward-fill NaNs with last known good voltage,
            #    then back-fill any remaining NaNs at the start.
            #    (analyze_day.py uses the same ffill/bfill strategy)
            df = pd.DataFrame(X_masked)
            X_filled = df.ffill().bfill().values.astype(np.float32)

            # 3. Normalise the filled, continuous data
            X_norm = ((X_filled - norm_mean) / norm_std).astype(np.float32)
            # ─────────────────────────────────────────────────────────────────

            # Optional Gaussian noise injection (for model stress-testing)
            if noise_std > 0.0:
                X_norm = X_norm + np.random.normal(0.0, noise_std, X_norm.shape).astype(np.float32)

            # Build a single sequence from the last SEQ_LEN (or fewer) steps
            window = min(n_steps, SEQ_LEN)
            seq = X_norm[-window:][np.newaxis, :, :].copy()

            # --- Median Baseline Fix (matches analyze_day.py) ---
            # Calculate the baseline using the median of up to the first 10 steps
            baseline = np.median(seq[:, :min(10, window), :], axis=1, keepdims=True)

            # Subtract the baseline so the live sequence always starts around 0.0
            seq = seq - baseline
            # ------------------------------------------------

            # Pad with zeros at the front if shorter than SEQ_LEN
            if window < SEQ_LEN:
                pad_len = SEQ_LEN - window
                pad = np.zeros((1, pad_len, seq.shape[2]), dtype=np.float32)
                seq = np.concatenate([pad, seq], axis=1)

            result = compute_anomaly_scores(model, seq, device=device)

            # ─── MACHINE-OFF MASKING + RECOVERY (matches analyze_day.py) ─────
            # Check if the machine is currently OFF at the very last step.
            # If so, or if it was off within the last 10 steps (recovery
            # window), suppress the score to avoid false positives during
            # power transitions.
            recovery_steps = 10
            tail_len = min(recovery_steps + 1, n_steps)
            tail_raw = X[-tail_len:]  # last N rows of *raw* (unmasked) data
            is_off_in_tail = np.any(tail_raw < 200.0, axis=1)  # per-step

            if np.any(is_off_in_tail):
                # Machine was off at some point in the recent window —
                # suppress the score
                result["scores"][0] = float('nan')
                log.debug("Score suppressed: machine off or in recovery")
            # ─────────────────────────────────────────────────────────────────

            now_utc = datetime.now(tz=timezone.utc)
            # Capture current raw PV values (last row of aligned data).
            # Replace NaN/Inf with None so they serialise as JSON null instead
            # of the non-standard NaN literal that breaks browser JSON.parse.
            pv_values = {
                pv_names[i]: (None if not np.isfinite(X[-1, i]) else float(X[-1, i]))
                for i in range(len(pv_names))
            }

            # Classify score against calibrated thresholds
            score_val = result["scores"][0]
            if math.isnan(score_val):
                severity = "suppressed"
            elif score_val > threshold_anomaly:
                severity = "anomaly"
            elif score_val > threshold_warning:
                severity = "warning"
            else:
                severity = "normal"

            # Serialise NaN as None for JSON compatibility
            score_json = None if math.isnan(score_val) else score_val

            record = {
                "timestamp": now_utc.isoformat(),
                "epoch_sec": now_utc.timestamp(),
                "anomaly_score": score_json,
                "max_score": result["max"],
                "mean_score": result["mean"],
                "severity": severity,
                "threshold_warning": threshold_warning,
                "threshold_anomaly": threshold_anomaly,
                "has_full_window": has_full_window,
                "pv_values": pv_values,
                "context_steps": n_steps,
                "noise_std": noise_std if noise_std > 0.0 else None,
            }
            writer.put(record)
            if score_json is not None:
                log.info(
                    "Score: %.4f  (steps=%d/%d, full=%s)",
                    score_val, n_steps, SEQ_LEN, has_full_window,
                )
            else:
                log.info(
                    "Score: suppressed (machine off/recovery)  (steps=%d/%d)",
                    n_steps, SEQ_LEN,
                )

        except Exception:
            log.exception("Inference error")

    log.info("Inference thread exiting")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Streaming anomaly-detection daemon")
    parser.add_argument(
        "--auto-bootstrap", action="store_true",
        help="Automatically bootstrap context if context.npz is missing",
    )
    parser.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        metavar="STD",
        help="Inject Gaussian noise with this std into the normalised input before "
             "inference (0 = off).  E.g. --noise-std 0.5 for moderate noise, "
             "--noise-std 2.0 for a strong perturbation.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Path to model checkpoint (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    # ── Load model first (to get grid parameters for bootstrap if needed) ──
    log.info("Loading model from %s", args.model)
    model, meta = load_model(args.model, device=args.device)
    model_step_sec = float(meta.get("step_sec", STEP_SEC))
    model_seq_len = meta.get("seq_len", SEQ_LEN)

    # ── Load or bootstrap context ─────────────────────────────────────────
    if CONTEXT_FILE.exists():
        log.info("Loading context from %s", CONTEXT_FILE)
        ctx = load_context(CONTEXT_FILE)
        age_h = (datetime.now(tz=timezone.utc).timestamp() - ctx["last_update"]) / 3600
        log.info(
            "  Context: %d steps, last updated %.1fh ago",
            ctx["X"].shape[0], age_h,
        )
        _set_context(ctx)
    elif args.auto_bootstrap:
        log.info(
            "No context file — bootstrapping from archiver …"
        )
        log.info(
            "  Using model grid: step_sec=%.1fs, seq_len=%d",
            model_step_sec, model_seq_len,
        )
        ctx = fetch_context(
            hours=CONTEXT_HOURS,
            step_sec=model_step_sec,
            seq_len=model_seq_len,
        )
        save_context(ctx)
        _set_context(ctx)
    else:
        log.error(
            "No context file at %s.  Run:\n"
            "    python -m jobs.bootstrap_context\n"
            "  or start with --auto-bootstrap",
            CONTEXT_FILE,
        )
        sys.exit(1)

    # Load calibrated thresholds from checkpoint (saved by train_oneclass_llrf.py).
    threshold_warning = float(meta.get("threshold_warning", 0.5))
    threshold_anomaly = float(meta.get("threshold_anomaly", 1.0))
    if "threshold_warning" not in meta:
        log.warning(
            "Checkpoint has no calibrated thresholds — using defaults 0.5/1.0. "
            "Re-run train_oneclass_llrf.py to compute proper thresholds."
        )

    log.info(
        "  input_dim=%d  seq_len=%d  step_sec=%s  latent_dim=%d",
        meta["input_dim"], meta["seq_len"], meta.get("step_sec"), meta["latent_dim"],
    )
    log.info(
        "  threshold_warning=%.4f  threshold_anomaly=%.4f",
        threshold_warning, threshold_anomaly,
    )

    # ── Start worker threads ──────────────────────────────────────────────
    stop_event = threading.Event()
    inference_queue: queue.Queue = queue.Queue(maxsize=10)

    writer = ResultsWriter()
    writer.start()

    collector_thread = threading.Thread(
        target=_collector_loop,
        args=(stop_event, inference_queue),
        name="collector",
        daemon=True,
    )
    inference_thread = threading.Thread(
        target=_inference_loop,
        args=(stop_event, inference_queue, writer, model, meta, args.noise_std,
              threshold_warning, threshold_anomaly),
        name="inference",
        daemon=True,
    )

    collector_thread.start()
    inference_thread.start()

    log.info(
        "Daemon running — collecting every %ds, results → %s",
        COLLECTION_INTERVAL_SEC, STREAMING_DIR / "results",
    )

    # ── Graceful shutdown on SIGINT / SIGTERM ─────────────────────────────
    def _shutdown(signum, frame):
        log.info("Received signal %d — shutting down …", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Block main thread until stop
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
    except KeyboardInterrupt:
        stop_event.set()

    collector_thread.join(timeout=5)
    inference_thread.join(timeout=5)
    writer.stop()

    # Final context save
    ctx = _get_context()
    if ctx is not None:
        save_context(ctx)
        log.info("Final context saved")

    log.info("Daemon stopped")


if __name__ == "__main__":
    main()

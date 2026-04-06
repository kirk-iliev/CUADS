#!/usr/bin/env python3
"""
Anomaly Service Orchestrator

Manages multiple anomaly detection instances based on config.json.
1. Trains missing models.
2. Runs parallel streaming inference for each instance.
"""

import json
import logging
import math
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from caproto.threading.client import Context as CAContext

from utils.daq import get_pv, BASE_URL
from models.oneclass_gru import load_model, compute_anomaly_scores
from jobs.bootstrap_context import fetch_context, _parse_archiver_points
from utils.training_service import run_training_for_instance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("orchestrator")

LOCAL_TZ = ZoneInfo("America/Los_Angeles")

class AnomalyInstance(threading.Thread):
    def __init__(self, config):
        super().__init__(name=config["instance_name"], daemon=True)
        self.config = config
        self.name = config["instance_name"]
        self.pvs = config["pvs"]
        self.checkpoint = Path(config["checkpoint_path"])

        self.i_cfg = config["inference"]
        self.interval = self.i_cfg.get("collection_interval_sec", 10)
        self.context_hours = self.i_cfg.get("context_hours", 2)

        self.stop_event = threading.Event()

        # CA output PV
        self.score_pv_name = config["inference"].get("output_pvs", {}).get("score")
        self._ca_ctx = None
        self._score_pv = None
        # Check if we are in tunnel mode (localhost/127.0.0.1)
        self.tunnel_mode = "localhost" in str(BASE_URL) or "127.0.0.1" in str(BASE_URL)

        # JSONL score log — one file per run, opened at bootstrap
        run_ts = datetime.now(tz=LOCAL_TZ).strftime("%Y%m%d_%H%M%S")
        scores_dir = PROJECT_ROOT / "data" / "anomaly_scores"
        scores_dir.mkdir(parents=True, exist_ok=True)
        self.score_log_path = scores_dir / f"{self.name}_{run_ts}.jsonl"
        self.score_log = None

        # Runtime state
        self.model = None
        self.meta = None
        self.context = None # {t_sec, X, pv_names, last_update}

    def load_and_bootstrap(self):
        log.info(f"Loading model from {self.checkpoint}...")
        self.model, self.meta = load_model(self.checkpoint, device="cpu")

        log.info(f"Bootstrapping {self.context_hours}h context (Berkeley Local Time)...")
        # Fetch context specifically for the last N hours in local Berkeley time
        end_now = datetime.now(tz=LOCAL_TZ)
        start_now = end_now - timedelta(hours=self.context_hours)

        self.context = fetch_context(
            hours=self.context_hours,
            pv_names=self.pvs,
            step_sec=float(self.meta["step_sec"]),
            seq_len=int(self.meta["seq_len"]),
            start=start_now,
            end=end_now
        )
        log.info(f"Bootstrap complete. Initial context: {self.context['X'].shape[0]} steps.")
        self.score_log = open(self.score_log_path, "a", buffering=1)  # line-buffered
        log.info(f"Score log: {self.score_log_path}")

        if self.score_pv_name:
            if not self.tunnel_mode:
                self._ca_ctx = CAContext()
                (self._score_pv,) = self._ca_ctx.get_pvs(self.score_pv_name)
                log.info(f"CA score PV registered: {self.score_pv_name}")
            else:
                log.info(f"[{self.name}] SSH Tunnel detected (via {BASE_URL}). EPICS publishing to {self.score_pv_name} suppressed.")

    def run(self):
        try:
            self.load_and_bootstrap()
        except Exception:
            log.exception("Failed to initialize instance. Exiting thread.")
            return

        step_sec = float(self.meta["step_sec"])
        seq_len = int(self.meta["seq_len"])

        log.info(f"Starting inference loop (interval={self.interval}s, Berkeley Time)...")
        try:
            while not self.stop_event.is_set():
                start_time = time.monotonic()
                try:
                    self.tick(step_sec, seq_len)
                except Exception:
                    log.exception("Error during tick")

                elapsed = time.monotonic() - start_time
                self.stop_event.wait(max(0, self.interval - elapsed))
        finally:
            if self.score_log:
                self.score_log.close()
            if self._ca_ctx:
                self._ca_ctx.disconnect()

    def tick(self, step_sec, seq_len):
        # 1. Fetch latest raw points using Berkeley Local Time
        now = datetime.now(tz=LOCAL_TZ)
        query_start = now - timedelta(seconds=120)

        new_data = {}
        latest_raw_values = {}
        for pv in self.pvs:
            data, status = get_pv(pv, start=query_start, end=now, verbose=False)
            if status == 200 and data:
                t_raw, v_raw = _parse_archiver_points(data)
                if len(t_raw) > 0:
                    new_data[pv] = (t_raw, v_raw)
                    # Capture the absolute latest point for the console display
                    latest_raw_values[pv] = float(v_raw[-1])

        if new_data:
            self.merge(new_data, step_sec, seq_len)

        # 2. Run Inference and pass the true latest values for display
        self.inference(seq_len, latest_raw_values)

    def merge(self, new_data, step_sec, seq_len):
        # Extract current state
        old_t = self.context["t_sec"]
        old_X = self.context["X"]
        now_epoch = datetime.now(tz=LOCAL_TZ).timestamp()

        if len(old_t) == 0: return

        latest_old_hour = old_t[-1]
        # Calculate the next grid point
        next_grid_point = ((latest_old_hour // step_sec) + 1) * step_sec

        if now_epoch >= next_grid_point:
            # We've crossed into a new grid bucket
            new_grid = np.concatenate([old_t, [next_grid_point]])
            X_new = np.full((len(new_grid), len(self.pvs)), np.nan, dtype=np.float32)
            X_new[:-1] = old_X

            # Fill new slot with the nearest point to the grid boundary
            for col, pv in enumerate(self.pvs):
                if pv in new_data:
                    raw_t, raw_v = new_data[pv]
                    idx = np.searchsorted(raw_t, next_grid_point, side="right") - 1
                    idx = np.clip(idx, 0, len(raw_t)-1)
                    # Allow a small tolerance for grid alignment
                    if np.abs(raw_t[idx] - next_grid_point) < step_sec:
                        X_new[-1, col] = raw_v[idx]

            # Slide window if full
            if np.all(np.isfinite(X_new[-1])):
                if len(new_grid) > seq_len:
                    self.context["t_sec"] = new_grid[-seq_len:]
                    self.context["X"] = X_new[-seq_len:]
                else:
                    self.context["t_sec"] = new_grid
                    self.context["X"] = X_new
        else:
            # Still in the same bucket; update the last slot with the
            # absolute latest available data to keep inference fresh.
            for col, pv in enumerate(self.pvs):
                if pv in new_data:
                    raw_t, raw_v = new_data[pv]
                    # Use the most recent point available from the archiver
                    self.context["X"][-1, col] = raw_v[-1]

        self.context["last_update"] = now_epoch

    def _publish_score(self, score):
        """Publish anomaly score to EPICS PV via CA. score=None → NaN (machine off)."""
        if self._score_pv is None:
            return
        value = float("nan") if score is None else score
        try:
            self._score_pv.write([value], timeout=2.0)
        except Exception:
            log.warning("CA write failed for %s", self.score_pv_name, exc_info=True)

    def inference(self, seq_len, display_values=None):
        X = self.context["X"]
        n_steps = X.shape[0]

        if n_steps < 4: return

        # 1. Masking (Machine Off < 200V)
        X_masked = X.copy()
        X_masked[X_masked < 200.0] = np.nan
        df = pd.DataFrame(X_masked)
        X_filled = df.ffill().bfill().values.astype(np.float32)

        # 2. Normalization
        norm_mean = self.meta["norm_mean"]
        norm_std = self.meta["norm_std"]
        X_norm = ((X_filled - norm_mean) / norm_std).astype(np.float32)

        # 3. Sequence & Baseline
        window = min(n_steps, seq_len)
        seq = X_norm[-window:][np.newaxis, :, :].copy()
        baseline = np.median(seq[:, :min(10, window), :], axis=1, keepdims=True)
        seq = seq - baseline

        # Pad if short
        if window < seq_len:
            pad = np.zeros((1, seq_len - window, seq.shape[2]), dtype=np.float32)
            seq = np.concatenate([pad, seq], axis=1)

        # 4. Forward
        result = compute_anomaly_scores(self.model, seq, device="cpu")
        score = result["scores"][0]

        # 5. Recovery Masking
        recovery_steps = 10
        tail_len = min(recovery_steps + 1, n_steps)
        tail_raw = X[-tail_len:]
        is_off_in_tail = np.any(tail_raw < 200.0)

        status = "NORMAL"
        if is_off_in_tail:
            score_str = "SUPPRESSED (OFF)"
            status = "OFF"
        else:
            if score > self.meta["threshold_anomaly"]:
                status = "ANOMALY"
            elif score > self.meta["threshold_warning"]:
                status = "WARNING"
            score_str = f"{score:.4f}"

        # 6. Log to JSONL and publish to console
        now_local = datetime.now(tz=LOCAL_TZ)
        pv_vals = {pv: display_values.get(pv, float("nan")) for pv in self.pvs} if display_values else dict(zip(self.pvs, X[-1].tolist()))
        entry = {
            "ts": now_local.isoformat(timespec="seconds"),
            "epoch": now_local.timestamp(),
            "instance": self.name,
            "pvs": pv_vals,
            "score": None if status == "OFF" else round(float(score), 6),
            "status": status,
        }
        if self.score_log:
            self.score_log.write(json.dumps(entry) + "\n")

        self._publish_score(None if status == "OFF" else float(score))

        vals = list(pv_vals.values())
        print(f"[{self.name}] {now_local.strftime('%H:%M:%S PST/PDT')} | Score: {score_str} | Status: {status} | PVs: {vals}")

def main():
    config_path = PROJECT_ROOT / "config.json"
    if not config_path.exists():
        log.error("config.json not found.")
        return

    with open(config_path) as f:
        instances_config = json.load(f)

    active_instances = []
    for inst_cfg in instances_config:
        name = inst_cfg["instance_name"]
        checkpoint = Path(inst_cfg["checkpoint_path"])

        # 1. Training Phase
        if not checkpoint.exists():
            log.info(f"[{name}] Checkpoint missing. Starting training...")
            try:
                run_training_for_instance(inst_cfg)
            except Exception:
                log.exception(f"[{name}] Training failed. Skipping instance.")
                continue

        # 2. Streaming Phase
        log.info(f"[{name}] Starting worker thread...")
        worker = AnomalyInstance(inst_cfg)
        worker.start()
        active_instances.append(worker)

    log.info("Orchestrator fully operational. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopping orchestrator...")
        for w in active_instances:
            w.stop_event.set()
        for w in active_instances:
            w.join()

if __name__ == "__main__":
    main()

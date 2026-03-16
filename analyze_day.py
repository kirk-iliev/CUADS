#!/usr/bin/env python3
"""
Fetch a full day of PV data from the archiver, run sliding-window anomaly
inference, and plot the results.

The time-grid resolution is always read from the model checkpoint (trained
at step_sec=3600, seq_len=24 → each window covers 24 hours).  Overriding
the step would mean feeding the model data at a timescale it was never
trained on, producing meaningless scores.

Usage examples
--------------
    # Score the full day (produces one score per hour)
    python analyze_day.py --date 2026-03-13

    # Inject Gaussian noise on the normalised input (for stress-testing)
    python analyze_day.py --date 2026-03-13 --noise-std 1.0

    # Save figure instead of showing it interactively
    python analyze_day.py --date 2026-03-13 --out anomaly_2026-03-13.png

The script fetches data directly from the archiver via utils.daq.get_pv,
so the tunnel / ARCHIVER_BASE_URL env var must be set up the same way as
for the streaming daemon.
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Single-day anomaly score analysis")
    p.add_argument(
        "--date",
        required=True,
        metavar="YYYY-MM-DD",
        help="UTC date to analyse",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "data" / "LLRF" / "results" / "llrf_oneclass_gru.pt",
        help="Path to model checkpoint",
    )
    p.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        metavar="STD",
        help="Inject Gaussian noise onto the normalised input (0 = off). "
             "Same scale as --noise-std in streaming_job.py.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Save the figure to FILE instead of displaying it interactively "
             "(e.g. --out day.png). Supported formats: png, pdf, svg.",
    )
    p.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    p.add_argument(
        "--threshold-warning",
        type=float,
        default=None,
        metavar="VAL",
        help="Override warning threshold from checkpoint (e.g. 0.05)",
    )
    p.add_argument(
        "--threshold-anomaly",
        type=float,
        default=None,
        metavar="VAL",
        help="Override anomaly threshold from checkpoint (e.g. 0.10)",
    )
    p.add_argument(
        "--week",
        action="store_true",
        help="Visualize a full week (±3 days from --date) instead of single day",
    )
    return p.parse_args()


# ── Data fetch ────────────────────────────────────────────────────────────────

def fetch_day(date_str: str, pv_names: list[str], context_hours: float = 24.0):
    """
    Fetch data for a UTC day *plus* ``context_hours`` of history before it.

    The extra context lets the model produce one score per hour of the target
    day instead of just a single score — each score represents the anomaly
    level of the 24-hour window ending at that hour.

    Returns (series, fetch_start, day_start, day_end).
    """
    from utils.daq import get_pv

    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    # Force the query to use local Berkeley midnight
    day_start = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=LOCAL_TZ)
    day_end = day_start + timedelta(days=1)
    fetch_start = day_start - timedelta(hours=context_hours)

    print(
        f"Fetching data for {date_str} UTC "
        f"(+ {context_hours:.0f}h context from {fetch_start.strftime('%Y-%m-%d %H:%M')} UTC) …"
    )
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for pv in pv_names:
        data, status = get_pv(pv, start=fetch_start, end=day_end, verbose=True)
        if status != 200 or not data:
            print(f"  [WARN] {pv}: HTTP {status}, no data returned")
            continue

        # Flatten the archiver JSON structure
        points = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "data" in item:
                    points.extend(item["data"])
        elif isinstance(data, dict) and "data" in data:
            points = data["data"]

        if not points:
            print(f"  [WARN] {pv}: 0 data points in response")
            continue

        t_sec = np.array(
            [p["secs"] + p.get("nanos", 0) * 1e-9 for p in points],
            dtype=np.float64,
        )
        vals = np.array([float(p["val"]) for p in points], dtype=np.float64)
        order = np.argsort(t_sec)
        t_sec, vals = t_sec[order], vals[order]
        series[pv] = (t_sec, vals)
        print(f"  {pv}: {len(t_sec):,} raw points")

    return series, fetch_start, day_start, day_end


# ── Alignment ─────────────────────────────────────────────────────────────────

def align_to_grid(
    series: dict,
    pv_names: list[str],
    day_start: datetime,
    day_end: datetime,
    step_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Snap raw series onto a uniform time grid covering [day_start, day_end).

    Returns (X [n_steps × n_pvs], t_sec [n_steps]).
    Each grid point gets the nearest raw sample value (forward-filled).
    Rows where any PV is NaN are left as-is (not dropped, so the full day
    shape is preserved for plotting).
    """
    t0 = day_start.timestamp()
    t1 = day_end.timestamp()
    grid = np.arange(t0, t1, step_sec)
    n_pvs = len(pv_names)
    X = np.full((len(grid), n_pvs), np.nan, dtype=np.float32)

    for col, pv in enumerate(pv_names):
        if pv not in series:
            continue
        t_raw, v_raw = series[pv]
        idx = np.searchsorted(t_raw, grid, side="right") - 1
        idx = np.clip(idx, 0, len(t_raw) - 1)
        # Mask points before the first raw sample
        before_start = grid < t_raw[0]
        X[:, col] = v_raw[idx]
        X[before_start, col] = np.nan

    return X, grid


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    X: np.ndarray,
    t_sec: np.ndarray,
    model,
    meta: dict,
    step_sec: float,
    noise_std: float = 0.0,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    seq_len = meta["seq_len"]
    norm_mean = meta["norm_mean"]
    norm_std = meta["norm_std"]

    trained_step = meta.get("step_sec", 3600.0)
    if abs(step_sec - trained_step) > 1.0:
        raise ValueError(f"step_sec={step_sec}s error...")

    n_steps = X.shape[0]
    n_windows = max(0, n_steps - seq_len + 1)
    if n_windows == 0:
        raise ValueError("Not enough steps...")

    print(f"Running inference: {n_windows:,} windows...")

    # ─── THE NEW HLV BRIDGE LOGIC ────────────────────────────────────────────

    # 1. Mask out the trips (< 200V) with NaNs
    X_masked = X.copy()
    X_masked[X_masked < 200.0] = np.nan

    # 2. Forward Fill: Replace the NaNs with the LAST KNOWN GOOD VOLTAGE.
    # We use bfill() at the end just in case the day *started* with a trip.
    df = pd.DataFrame(X_masked)
    X_filled = df.ffill().bfill().values.astype(np.float32)

    # 3. Normalise the filled, continuous data
    X_norm = ((X_filled - norm_mean) / norm_std).astype(np.float32)
    # ─────────────────────────────────────────────────────────────────────────

    if noise_std > 0.0:
        X_norm += np.random.normal(0.0, noise_std, X_norm.shape).astype(np.float32)

    # Build all windows
    idx = np.arange(n_windows)[:, None] + np.arange(seq_len)[None, :]
    seqs = X_norm[idx].copy()

    # Median Baseline Fix
    baselines = np.median(seqs[:, :10, :], axis=1, keepdims=True)
    seqs = seqs - baselines

    from models.oneclass_gru import compute_anomaly_scores
    result = compute_anomaly_scores(model, seqs, device=device)
    scores = np.array(result["scores"], dtype=np.float64)

    # ─── EXACT MASKING (NO SHADOWS) ──────────────────────────────────────────
    # Instead of checking the whole window, ONLY check the very last step.
    # If the machine is OFF at this exact minute, hide the score.
    current_minute_idx = seq_len - 1 + np.arange(n_windows)
    is_currently_off = np.any(X[current_minute_idx] < 200.0, axis=1)

    # Create a mask that includes the 'off' time PLUS 10 minutes after turning on
    hide_score_mask = is_currently_off.copy()
    recovery_minutes = 10
    for i in range(1, recovery_minutes + 1):
        hide_score_mask[i:] |= is_currently_off[:-i]

    scores[hide_score_mask] = np.nan
    # ─────────────────────────────────────────────────────────────────────────

    t_center = t_sec[seq_len - 1 : seq_len - 1 + n_windows]
    return scores, t_center


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(
    scores: np.ndarray,
    t_center: np.ndarray,
    X_raw: np.ndarray,
    t_raw: np.ndarray,
    pv_names: list[str],
    date_str: str,
    step_sec: float,
    seq_len: int,
    noise_std: float,
    out_path: Path | None,
    threshold_warning: float = 0.5,
    threshold_anomaly: float = 1.0,
):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.gridspec import GridSpec

    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")

    # Convert epoch seconds directly to local Pacific Time datetimes for the X-axis
    dt_scores = [datetime.fromtimestamp(t, tz=LOCAL_TZ) for t in t_center]
    dt_raw = [datetime.fromtimestamp(t, tz=LOCAL_TZ) for t in t_raw]

    colors_pv = ["#42a5f5", "#ff7043", "#66bb6a", "#ffa726"]

    fig = plt.figure(figsize=(14, 8), facecolor="#0f1117")
    gs = GridSpec(2, 1, figure=fig, hspace=0.35, top=0.90, bottom=0.08, left=0.07, right=0.97)

    shared_ax = None

    # ── Top panel: raw PV signals ─────────────────────────────────────────
    ax_pv = fig.add_subplot(gs[0])
    for col, pv in enumerate(pv_names):
        vals = X_raw[:, col]
        label = pv.split(":")[-1]
        ax_pv.plot(dt_raw, vals, lw=0.8, color=colors_pv[col % len(colors_pv)], label=label)
    ax_pv.set_ylabel("PV Value", color="#aaa", fontsize=10)
    ax_pv.set_title(
        f"Raw PV Signals — {date_str}",
        color="#e0e0e0",
        fontsize=11,
        pad=6,
    )
    ax_pv.legend(
        loc="upper right",
        fontsize=9,
        facecolor="#1a1d2e",
        edgecolor="#2a2d3e",
        labelcolor="#ddd",
    )
    shared_ax = ax_pv

    # ── Bottom panel: anomaly scores ──────────────────────────────────────
    ax_sc = fig.add_subplot(gs[1], sharex=shared_ax)

    # Scale y-axis to the actual data range so variance is visible.
    # Threshold lines are drawn regardless; if they fall above the visible
    # range an arrow annotation is added instead of stretching the axis.
    valid_scores = scores[np.isfinite(scores)]
    if len(valid_scores) > 0:
        y_top = valid_scores.max() * 1.4
        y_top = max(y_top, valid_scores.max() + 0.005)  # always a little headroom
    else:
        y_top = 0.2
    ax_sc.set_ylim(0, y_top)

    for threshold, color, label in [
        (threshold_warning, "#ffa726", f"Warning {threshold_warning:.4f}"),
        (threshold_anomaly, "#ef5350", f"Anomaly {threshold_anomaly:.4f}"),
    ]:
        if threshold <= y_top:
            ax_sc.axhspan(threshold, y_top, alpha=0.06, color=color, zorder=0)
            ax_sc.axhline(threshold, color=color, lw=0.8, ls="--", alpha=0.7, label=label)
        else:
            # Threshold is above the visible range — annotate with an arrow
            ax_sc.annotate(
                f"▲ {label}",
                xy=(0.01, 0.97), xycoords="axes fraction",
                color=color, fontsize=8, va="top",
            )

    # Colour points by severity
    valid = np.isfinite(scores)
    sc_vals = scores[valid]
    sc_times = [dt_scores[i] for i in range(len(scores)) if valid[i]]
    point_colors = [
        "#ef5350" if s > threshold_anomaly else "#ffa726" if s > threshold_warning else "#4fc3f7"
        for s in sc_vals
    ]
    ax_sc.scatter(sc_times, sc_vals, c=point_colors, s=4, zorder=3, linewidths=0)
    # Let Matplotlib see the NaNs so it breaks the line and creates a clean visual gap
    ax_sc.plot(dt_scores, scores, color="#4fc3f7", lw=0.7, alpha=0.5, zorder=2)

    noise_label = f"  |  noise σ={noise_std}" if noise_std > 0.0 else ""
    if step_sec < 60:
        step_label = f"{step_sec:.0f}s"
    elif step_sec < 3600:
        step_label = f"{step_sec/60:.0f}m"
    else:
        step_label = f"{step_sec/3600:.0f}h"
    ax_sc.set_title(
        f"Anomaly Score — {date_str}  "
        f"(seq_len={seq_len} × {step_label} steps{noise_label})",
        color="#e0e0e0",
        fontsize=11,
        pad=6,
    )
    ax_sc.set_ylabel("Anomaly Score", color="#aaa", fontsize=10)
    ax_sc.set_xlabel("Time (PST/PDT)", color="#aaa", fontsize=10)
    ax_sc.legend(
        loc="upper right",
        fontsize=9,
        facecolor="#1a1d2e",
        edgecolor="#2a2d3e",
        labelcolor="#ddd",
    )

    # ── Common styling ────────────────────────────────────────────────────
    for ax in (ax_pv, ax_sc):
        ax.set_facecolor("#1a1d2e")
        ax.tick_params(colors="#888", which="both", labelsize=9)
        ax.spines[:].set_color("#2a2d3e")
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_color("#888")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle(
        f"LLRF Anomaly Detection — {date_str}",
        color="#4fc3f7",
        fontsize=13,
        fontweight="bold",
    )

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Figure saved → {out_path}")
    else:
        plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load model ────────────────────────────────────────────────────────
    from models.oneclass_gru import load_model, PV_NAMES

    print(f"Loading model from {args.model} …")
    model, meta = load_model(args.model, device=args.device)
    pv_names = meta["pv_names"]
    step_sec = float(meta.get("step_sec", 3600.0))
    seq_len = meta["seq_len"]

    # Load calibrated thresholds from checkpoint (saved by train_oneclass_llrf.py).
    # Fall back to crude heuristic if checkpoint predates the threshold fields.
    threshold_warning = float(meta.get("threshold_warning", 0.5))
    threshold_anomaly = float(meta.get("threshold_anomaly", 1.0))
    if "threshold_warning" not in meta:
        print(
            "  [WARN] Checkpoint has no calibrated thresholds — using defaults 0.5/1.0.\n"
            "         Re-run train_oneclass_llrf.py to compute proper thresholds."
        )

    # Allow CLI overrides (useful for fine-tuning without retraining)
    if args.threshold_warning is not None:
        print(f"  [OVERRIDE] threshold_warning {threshold_warning:.4f} → {args.threshold_warning:.4f}")
        threshold_warning = args.threshold_warning
    if args.threshold_anomaly is not None:
        print(f"  [OVERRIDE] threshold_anomaly {threshold_anomaly:.4f} → {args.threshold_anomaly:.4f}")
        threshold_anomaly = args.threshold_anomaly

    # step_sec comes from the checkpoint — always use the trained value so
    # the model sees sequences in the same format it was trained on.
    print(
        f"  input_dim={meta['input_dim']}  seq_len={seq_len}  "
        f"step_sec={step_sec}s  window_span={seq_len * step_sec / 3600:.1f} h"
    )
    print(
        f"  threshold_warning={threshold_warning:.4f}  "
        f"threshold_anomaly={threshold_anomaly:.4f}"
    )

    # ── Check if week mode or single day ──────────────────────────────────
    if args.week:
        _main_week_mode(
            args, model, meta, pv_names, step_sec, seq_len,
            threshold_warning, threshold_anomaly
        )
    else:
        _main_single_day_mode(
            args, model, meta, pv_names, step_sec, seq_len,
            threshold_warning, threshold_anomaly
        )


def _main_single_day_mode(
    args, model, meta, pv_names, step_sec, seq_len,
    threshold_warning, threshold_anomaly
):
    """Original single-day analysis and plotting."""
    # ── Fetch data ────────────────────────────────────────────────────────
    # Pre-fetch seq_len hours of context before the target day so we get
    # one sliding-window score per hour of the day (not just one total).
    context_hours = seq_len * step_sec / 3600.0
    series, fetch_start, day_start, day_end = fetch_day(
        args.date, pv_names, context_hours=context_hours
    )

    if not series:
        print("[ERROR] No data returned from archiver for any PV. Check tunnel/connection.")
        sys.exit(1)

    # Full aligned grid (context + target day) — used for inference
    X_full, t_full = align_to_grid(series, pv_names, fetch_start, day_end, step_sec)
    print(f"Aligned grid: {X_full.shape[0]:,} steps at {step_sec}s resolution "
          f"({fetch_start.strftime('%Y-%m-%d %H:%M')} → {day_end.strftime('%Y-%m-%d %H:%M')} UTC)")

    # Target-day-only grid — used for the raw PV plot
    X_raw, t_raw = align_to_grid(series, pv_names, day_start, day_end, step_sec)

    # ── Inference ─────────────────────────────────────────────────────────
    scores_all, t_center_all = run_inference(
        X_full, t_full, model, meta,
        step_sec=step_sec,
        noise_std=args.noise_std,
        device=args.device,
    )

    # Keep only scores whose timestamp falls within the target day
    day_mask = (t_center_all >= day_start.timestamp()) & (t_center_all < day_end.timestamp())
    scores   = scores_all[day_mask]
    t_center = t_center_all[day_mask]
    print(f"Scores within {args.date}: {len(scores)} windows")

    valid_scores = scores[np.isfinite(scores)]
    if len(valid_scores) > 0:
        print(
            f"\nScore summary for {args.date}:\n"
            f"  n_windows : {len(scores):,}\n"
            f"  mean      : {valid_scores.mean():.4f}\n"
            f"  max       : {valid_scores.max():.4f}\n"
            f"  p95       : {np.percentile(valid_scores, 95):.4f}\n"
            f"  > warning : {(valid_scores > threshold_warning).sum():,} ({100*(valid_scores > threshold_warning).mean():.1f}%)\n"
            f"  > anomaly : {(valid_scores > threshold_anomaly).sum():,} ({100*(valid_scores > threshold_anomaly).mean():.1f}%)"
        )

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_results(
        scores, t_center,
        X_raw, t_raw,
        pv_names,
        date_str=args.date,
        step_sec=step_sec,
        seq_len=seq_len,
        noise_std=args.noise_std,
        out_path=args.out,
        threshold_warning=threshold_warning,
        threshold_anomaly=threshold_anomaly,
    )


def _main_week_mode(
    args, model, meta, pv_names, step_sec, seq_len,
    threshold_warning, threshold_anomaly
):
    """Week-long analysis and multi-day plotting."""
    from plot_week_helper import plot_week_results

    # Parse center date
    center_date = datetime.strptime(args.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start_date = center_date - timedelta(days=3)

    print(f"\nWeek mode: analyzing {start_date.strftime('%Y-%m-%d')} → {(center_date + timedelta(days=3)).strftime('%Y-%m-%d')}")
    print(f"(center date: {args.date})\n")

    context_hours = seq_len * step_sec / 3600.0
    week_data = []

    for day_offset in range(7):
        current_date = start_date + timedelta(days=day_offset)
        day_str = current_date.strftime("%Y-%m-%d")
        day_end = current_date + timedelta(days=1)

        print(f"  {day_str}...", end=" ", flush=True)

        try:
            # Fetch data
            series, fetch_start, day_start_tz, day_end_tz = fetch_day(
                day_str, pv_names, context_hours=context_hours
            )

            if not series:
                print("✗ no data")
                week_data.append({"date_str": day_str, "status": "NO_DATA"})
                continue

            # Align
            X_full, t_full = align_to_grid(series, pv_names, fetch_start, day_end_tz, step_sec)
            X_raw, t_raw = align_to_grid(series, pv_names, day_start_tz, day_end_tz, step_sec)

            # Infer
            scores_all, t_center_all = run_inference(
                X_full, t_full, model, meta,
                step_sec=step_sec,
                device=args.device,
            )

            # Filter to target day
            day_mask = (t_center_all >= day_start_tz.timestamp()) & (t_center_all < day_end_tz.timestamp())
            scores = scores_all[day_mask]
            t_center = t_center_all[day_mask]

            valid = np.isfinite(scores)
            if valid.sum() == 0:
                print("✗ no scores")
                week_data.append({"date_str": day_str, "status": "NO_SCORES"})
                continue

            print(f"✓")
            week_data.append({
                "date_str": day_str,
                "status": "OK",
                "scores": scores,
                "t_center": t_center,
                "X_raw": X_raw,
                "t_raw": t_raw,
                "pv_names": pv_names,
            })

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"✗ {type(e).__name__}")
            week_data.append({"date_str": day_str, "status": f"ERROR"})

    print()

    # Generate week plot
    out_file = args.out
    if out_file is None:
        out_file = Path(f"llrf_week_{args.date}.png")

    plot_week_results(
        week_data,
        args.date,
        threshold_warning=threshold_warning,
        threshold_anomaly=threshold_anomaly,
        out_path=out_file,
    )


if __name__ == "__main__":
    main()

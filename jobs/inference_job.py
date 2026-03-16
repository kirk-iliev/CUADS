#!/usr/bin/env python3
"""
Daily inference job for LLRF anomaly detection.

Loads the trained one-class GRU model, runs inference on a daily data file
produced by collector_job.py, and saves anomaly scores to JSON.

Designed to run as a cron job ~30 min after collector_job:
    30 2 * * * cd /path/to/project && python -m jobs.inference_job

Manual / testing usage:
    python -m jobs.inference_job                          # yesterday
    python -m jobs.inference_job --date 2026-03-10        # specific date
    python -m jobs.inference_job --data-file data/daily/LLRF_2026-03-10.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Resolve project root so imports work when invoked via cron
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from models.oneclass_gru import (
    build_aligned_matrix,
    build_sequences,
    compute_anomaly_scores,
    load_model,
)
from jobs.publisher import try_publish

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

DEFAULT_MODEL = PROJECT_ROOT / "data" / "LLRF" / "results" / "llrf_oneclass_gru.pt"
DAILY_DIR = PROJECT_ROOT / "data" / "daily"
RESULTS_DIR = PROJECT_ROOT / "data" / "daily" / "anomaly_scores"


def infer_daily(
    data_file: Path,
    model_path: Path = DEFAULT_MODEL,
    device: str = "cpu",
) -> dict:
    """
    Run anomaly-score inference on a daily data file.

    Returns a dict with timestamps, per-sequence anomaly scores, and summary stats.
    """
    print(f"Loading model from {model_path} ...")
    model, meta = load_model(model_path, device=device)

    seq_len = meta["seq_len"]
    step_sec = meta.get("step_sec", 3600.0)
    norm_mean = meta["norm_mean"]
    norm_std = meta["norm_std"]
    pv_names = meta["pv_names"]

    print(f"Loading daily data from {data_file} ...")
    X, t_sec, _ = build_aligned_matrix(
        data_dir=None,
        step_sec=step_sec,
        min_value=0.0,  # keep all data; model handles normalization
        pv_names=pv_names,
        source="daily",
        daily_file=data_file,
    )

    if X.shape[0] == 0:
        raise ValueError("No valid data points after alignment")

    # Normalize using training stats
    X_norm = ((X - norm_mean) / norm_std).astype(np.float32)

    stride = max(1, seq_len // 2)
    print(f"Building sequences (seq_len={seq_len}, stride={stride}) ...")
    seqs, t_center = build_sequences(X_norm, t_sec, seq_len, stride=stride)
    print(f"  {seqs.shape[0]} sequences")

    print("Computing anomaly scores ...")
    result = compute_anomaly_scores(model, seqs, device=device)

    # Include calibrated thresholds from the checkpoint
    result["threshold_warning"] = float(meta.get("threshold_warning", 0.5))
    result["threshold_anomaly"] = float(meta.get("threshold_anomaly", 1.0))

    # Attach timestamps as ISO strings for readability
    result["timestamps"] = [
        datetime.fromtimestamp(float(s), tz=timezone.utc).isoformat()
        for s in t_center
    ]
    result["timestamps_epoch"] = t_center.tolist()
    result["data_file"] = str(data_file)
    result["model_file"] = str(model_path)
    result["n_sequences"] = len(seqs)

    return result


def main():
    parser = argparse.ArgumentParser(description="LLRF daily anomaly inference")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--date",
        type=str,
        default=None,
        help="Run inference for this date (YYYY-MM-DD). "
        "Looks for data/daily/LLRF_YYYY-MM-DD.json.",
    )
    group.add_argument(
        "--data-file",
        type=Path,
        default=None,
        help="Explicit path to a daily data JSON file.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Model checkpoint (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Output directory for scores (default: {RESULTS_DIR})",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device (cpu/cuda)",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Skip PV publishing even if pyepics is available.",
    )
    parser.add_argument(
        "--dry-run-publish",
        action="store_true",
        help="Log what would be published to PVs without connecting to CA.",
    )
    args = parser.parse_args()

    # Resolve which data file to use
    if args.data_file:
        data_file = args.data_file.resolve()
        date_str = data_file.stem.replace("LLRF_", "")
    elif args.date:
        date_str = args.date
        data_file = DAILY_DIR / f"LLRF_{date_str}.json"
    else:
        # Default: yesterday
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        date_str = yesterday
        data_file = DAILY_DIR / f"LLRF_{yesterday}.json"

    if not data_file.exists():
        print(
            f"✗ Data file not found: {data_file}\n"
            f"  Run collector_job first, or pass --data-file / --date.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        result = infer_daily(data_file, model_path=args.model, device=args.device)
    except Exception as e:
        print(f"✗ Inference failed: {e}", file=sys.stderr)
        sys.exit(1)

    # ── Save results (always — this is the authoritative record) ──────────────
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"anomaly_{date_str}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'─'*50}")
    print(f"✓ Results saved → {out_file}")
    print(f"  Sequences scored : {result['n_sequences']}")
    print(f"  Mean anomaly     : {result['mean']:.4f}")
    print(f"  Max anomaly      : {result['max']:.4f}")
    print(f"  95th percentile  : {result['percentile_95']:.4f}")

    # ── Publish to PVs (best-effort — never blocks or fails the job) ──────────
    if not args.no_publish:
        print(f"{'─'*50}")
        print("Publishing to PVs ...")
        try_publish(result, dry_run=args.dry_run_publish)
    else:
        print("PV publish skipped (--no-publish).")
        print(f"  To publish later:  python -m jobs.publisher --date {date_str}")


if __name__ == "__main__":
    main()

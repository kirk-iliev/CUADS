#!/usr/bin/env python3
"""
Run week-long anomaly inference with the 1-minute LLRF GRU checkpoint.

The script reuses the same fetch/alignment/inference path as `analyze_day.py`,
but summarizes a multi-day interval and can optionally save a week-view plot.

Examples
--------
    # Run a standard 7-day analysis starting on 2026-03-07
    python analyze_week_1min.py --start-date 2026-03-07

    # Save a week plot and JSON summary
    python analyze_week_1min.py --start-date 2026-03-07 --plot --out-json week.json

    # Override thresholds from the checkpoint
    python analyze_week_1min.py --start-date 2026-03-07 \
        --threshold-warning 0.06 --threshold-anomaly 0.09
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from analyze_day import align_to_grid, fetch_day, run_inference
from models.oneclass_gru import load_model
from plot_week_helper import plot_week_results


DEFAULT_MODEL = PROJECT_ROOT / "data" / "LLRF_1min" / "results" / "llrf_1min_gru.pt"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run week-long inference with the 1-minute LLRF GRU model"
    )
    parser.add_argument(
        "--start-date",
        required=True,
        metavar="YYYY-MM-DD",
        help="UTC start date of the analysis window",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of UTC days to analyse (default: 7)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        metavar="STD",
        help="Inject Gaussian noise onto the normalised input (default: 0)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device to use for inference (default: cpu)",
    )
    parser.add_argument(
        "--threshold-warning",
        type=float,
        default=None,
        metavar="VAL",
        help="Override warning threshold from checkpoint",
    )
    parser.add_argument(
        "--threshold-anomaly",
        type=float,
        default=None,
        metavar="VAL",
        help="Override anomaly threshold from checkpoint",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate a week-view PNG using plot_week_helper.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional output PNG path for the week-view plot",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional output JSON path for the per-day summary",
    )
    return parser.parse_args()


def summarize_scores(scores: np.ndarray, threshold_warning: float, threshold_anomaly: float) -> dict:
    valid = scores[np.isfinite(scores)]
    if len(valid) == 0:
        return {
            "status": "NO_SCORES",
            "n_windows": int(len(scores)),
            "n_valid": 0,
            "mean": None,
            "max": None,
            "p95": None,
            "warning_count": 0,
            "anomaly_count": 0,
        }

    return {
        "status": "OK",
        "n_windows": int(len(scores)),
        "n_valid": int(len(valid)),
        "mean": float(valid.mean()),
        "max": float(valid.max()),
        "p95": float(np.percentile(valid, 95)),
        "warning_count": int((valid > threshold_warning).sum()),
        "anomaly_count": int((valid > threshold_anomaly).sum()),
    }


def print_summary_table(results: list[dict]):
    print("\n" + "=" * 96)
    print("WEEKLY SUMMARY")
    print("=" * 96)
    print(
        f"{'Date':<12} {'Day':<10} {'Status':<10} {'Windows':>8} {'Valid':>8} "
        f"{'Mean':>10} {'Max':>10} {'P95':>10} {'Warn':>8} {'Anom':>8}"
    )
    print("-" * 96)

    for row in results:
        if row["status"] == "OK":
            print(
                f"{row['date']:<12} {row['day_of_week']:<10} {row['status']:<10} "
                f"{row['n_windows']:>8} {row['n_valid']:>8} "
                f"{row['mean']:>10.4f} {row['max']:>10.4f} {row['p95']:>10.4f} "
                f"{row['warning_count']:>8} {row['anomaly_count']:>8}"
            )
        else:
            print(
                f"{row['date']:<12} {row['day_of_week']:<10} {row['status']:<10} "
                f"{row.get('n_windows', 0):>8} {row.get('n_valid', 0):>8} "
                f"{'-':>10} {'-':>10} {'-':>10} {0:>8} {0:>8}"
            )

    ok_rows = [row for row in results if row["status"] == "OK"]
    if ok_rows:
        print("-" * 96)
        print(
            f"Overall: days_ok={len(ok_rows)}/{len(results)}  "
            f"mean_of_means={np.mean([row['mean'] for row in ok_rows]):.4f}  "
            f"max_score={np.max([row['max'] for row in ok_rows]):.4f}  "
            f"total_warnings={sum(row['warning_count'] for row in ok_rows)}  "
            f"total_anomalies={sum(row['anomaly_count'] for row in ok_rows)}"
        )
    print("=" * 96 + "\n")


def build_json_payload(
    args,
    meta: dict,
    threshold_warning: float,
    threshold_anomaly: float,
    results: list[dict],
) -> dict:
    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date = start_date + timedelta(days=args.days)
    return {
        "model": str(args.model),
        "start_date": args.start_date,
        "end_date_exclusive": end_date.strftime("%Y-%m-%d"),
        "days": args.days,
        "step_sec": float(meta.get("step_sec", 60.0)),
        "seq_len": int(meta["seq_len"]),
        "window_span_minutes": float(meta["seq_len"]) * float(meta.get("step_sec", 60.0)) / 60.0,
        "threshold_warning": float(threshold_warning),
        "threshold_anomaly": float(threshold_anomaly),
        "pv_names": list(meta["pv_names"]),
        "results": results,
    }


def main():
    args = parse_args()

    if args.days <= 0:
        raise SystemExit("--days must be a positive integer")

    print(f"Loading model from {args.model} …")
    model, meta = load_model(args.model, device=args.device)
    pv_names = meta["pv_names"]
    step_sec = float(meta.get("step_sec", 60.0))
    seq_len = int(meta["seq_len"])
    context_hours = seq_len * step_sec / 3600.0

    threshold_warning = float(meta.get("threshold_warning", 0.5))
    threshold_anomaly = float(meta.get("threshold_anomaly", 1.0))
    if args.threshold_warning is not None:
        print(f"  [OVERRIDE] threshold_warning {threshold_warning:.4f} → {args.threshold_warning:.4f}")
        threshold_warning = args.threshold_warning
    if args.threshold_anomaly is not None:
        print(f"  [OVERRIDE] threshold_anomaly {threshold_anomaly:.4f} → {args.threshold_anomaly:.4f}")
        threshold_anomaly = args.threshold_anomaly

    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_date = start_date + timedelta(days=args.days)

    print(
        f"  input_dim={meta['input_dim']}  seq_len={seq_len}  step_sec={step_sec:.0f}s  "
        f"window_span={context_hours:.2f} h"
    )
    print(
        f"  threshold_warning={threshold_warning:.4f}  threshold_anomaly={threshold_anomaly:.4f}"
    )
    print(
        f"  analysing {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')} "
        f"({args.days} days)\n"
    )

    results = []
    week_plot_data = []

    for offset in range(args.days):
        day_start = start_date + timedelta(days=offset)
        day_str = day_start.strftime("%Y-%m-%d")
        day_end = day_start + timedelta(days=1)

        print(f"{day_str} ({day_start.strftime('%A')}) …", end=" ", flush=True)

        try:
            series, fetch_start, day_start_tz, day_end_tz = fetch_day(
                day_str,
                pv_names,
                context_hours=context_hours,
            )
            if not series:
                print("no data")
                results.append({
                    "date": day_str,
                    "day_of_week": day_start.strftime("%A"),
                    "status": "NO_DATA",
                    "n_windows": 0,
                    "n_valid": 0,
                    "mean": None,
                    "max": None,
                    "p95": None,
                    "warning_count": 0,
                    "anomaly_count": 0,
                })
                continue

            X_full, t_full = align_to_grid(series, pv_names, fetch_start, day_end_tz, step_sec)
            X_raw, t_raw = align_to_grid(series, pv_names, day_start_tz, day_end_tz, step_sec)
            scores_all, t_center_all = run_inference(
                X_full,
                t_full,
                model,
                meta,
                step_sec=step_sec,
                noise_std=args.noise_std,
                device=args.device,
            )

            day_mask = (
                (t_center_all >= day_start_tz.timestamp())
                & (t_center_all < day_end_tz.timestamp())
            )
            scores = scores_all[day_mask]
            t_center = t_center_all[day_mask]

            summary = summarize_scores(scores, threshold_warning, threshold_anomaly)
            summary.update({
                "date": day_str,
                "day_of_week": day_start.strftime("%A"),
            })
            results.append(summary)

            if summary["status"] == "OK":
                print(
                    f"ok ({summary['n_valid']} valid, {summary['warning_count']} warn, "
                    f"{summary['anomaly_count']} anom)"
                )
                week_plot_data.append({
                    "date_str": day_str,
                    "status": "OK",
                    "scores": scores,
                    "t_center": t_center,
                    "X_raw": X_raw,
                    "t_raw": t_raw,
                    "pv_names": pv_names,
                })
            else:
                print("no valid scores")
                week_plot_data.append({
                    "date_str": day_str,
                    "status": summary["status"],
                })

        except KeyboardInterrupt:
            print("interrupted")
            break
        except Exception as exc:
            print(f"error ({type(exc).__name__}: {exc})")
            results.append({
                "date": day_str,
                "day_of_week": day_start.strftime("%A"),
                "status": "ERROR",
                "n_windows": 0,
                "n_valid": 0,
                "mean": None,
                "max": None,
                "p95": None,
                "warning_count": 0,
                "anomaly_count": 0,
                "error": str(exc),
            })
            week_plot_data.append({
                "date_str": day_str,
                "status": "ERROR",
            })

    print_summary_table(results)

    if args.out_json is not None:
        payload = build_json_payload(args, meta, threshold_warning, threshold_anomaly, results)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON summary saved → {args.out_json}")

    if args.plot:
        plot_path = args.out
        if plot_path is None:
            plot_path = PROJECT_ROOT / (
                f"llrf_1min_week_{start_date.strftime('%Y-%m-%d')}_"
                f"{(end_date - timedelta(days=1)).strftime('%Y-%m-%d')}.png"
            )
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        center_idx = min(len(week_plot_data) - 1, max(0, args.days // 2))
        center_date_str = (start_date + timedelta(days=center_idx)).strftime("%Y-%m-%d")
        plot_week_results(
            week_plot_data,
            center_date_str=center_date_str,
            threshold_warning=threshold_warning,
            threshold_anomaly=threshold_anomaly,
            out_path=plot_path,
        )


if __name__ == "__main__":
    main()

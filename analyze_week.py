#!/usr/bin/env python3
"""Analyze a week of days (Feb 5 2026 in the middle)."""

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from models.oneclass_gru import load_model
from analyze_day import fetch_day, align_to_grid, run_inference

# Feb 5 in the middle → Feb 2-8 (Mon-Sun) or Feb 3-9 (Tue-Mon)
# Let's use Feb 3-9
start_date = datetime(2026, 2, 3, tzinfo=timezone.utc)
days = [start_date + timedelta(days=i) for i in range(7)]

# Load model once
model_path = Path("data/LLRF/results/llrf_oneclass_gru.pt")
model, meta = load_model(str(model_path), device="cpu")
pv_names = meta["pv_names"]
step_sec = float(meta.get("step_sec", 3600.0))
seq_len = meta["seq_len"]
threshold_warning = float(meta.get("threshold_warning", 0.5))
threshold_anomaly = float(meta.get("threshold_anomaly", 1.0))

print(f"\n{'='*80}")
print(f"WEEK ANALYSIS: Feb 3-9, 2026 (Feb 5 in middle)")
print(f"Thresholds: warning={threshold_warning:.4f}, anomaly={threshold_anomaly:.4f}")
print(f"{'='*80}\n")

results = []

for day in days:
    day_str = day.strftime("%Y-%m-%d")
    day_end = day + timedelta(days=1)

    print(f"Processing {day_str} ({day.strftime('%A')})...", end=" ", flush=True)

    try:
        # Fetch data for this day + context
        context_hours = seq_len * step_sec / 3600.0
        series, fetch_start, day_start_tz, day_end_tz = fetch_day(
            day_str, pv_names, context_hours=context_hours
        )

        if not series:
            print("✗ No data")
            results.append({
                "date": day_str,
                "day_of_week": day.strftime("%A"),
                "status": "NO_DATA",
                "n_windows": 0,
                "mean": np.nan,
                "max": np.nan,
                "p95": np.nan,
                "warning_count": 0,
                "anomaly_count": 0,
            })
            continue

        # Run inference
        X_full, t_full = align_to_grid(series, pv_names, fetch_start, day_end_tz, step_sec)
        scores_all, t_center_all = run_inference(
            X_full, t_full, model, meta,
            step_sec=step_sec,
            device="cpu",
        )

        # Filter to target day
        day_mask = (t_center_all >= day_start_tz.timestamp()) & (t_center_all < day_end_tz.timestamp())
        scores = scores_all[day_mask]

        valid = np.isfinite(scores)
        if valid.sum() == 0:
            print("✗ No valid scores")
            results.append({
                "date": day_str,
                "day_of_week": day.strftime("%A"),
                "status": "NO_SCORES",
                "n_windows": 0,
                "mean": np.nan,
                "max": np.nan,
                "p95": np.nan,
                "warning_count": 0,
                "anomaly_count": 0,
            })
            continue

        score_vals = scores[valid]
        warning_count = (scores > threshold_warning).sum()
        anomaly_count = (scores > threshold_anomaly).sum()

        print(f"✓ ({warning_count} warn, {anomaly_count} anom)")

        results.append({
            "date": day_str,
            "day_of_week": day.strftime("%A"),
            "status": "OK",
            "n_windows": len(scores),
            "mean": float(score_vals.mean()),
            "max": float(score_vals.max()),
            "p95": float(np.percentile(score_vals, 95)),
            "warning_count": int(warning_count),
            "anomaly_count": int(anomaly_count),
        })

    except KeyboardInterrupt:
        print("↓ interrupted")
        break
    except Exception as e:
        print(f"✗ {type(e).__name__}")
        results.append({
            "date": day_str,
            "day_of_week": day.strftime("%A"),
            "status": f"ERROR: {type(e).__name__}",
            "n_windows": 0,
            "mean": np.nan,
            "max": np.nan,
            "p95": np.nan,
            "warning_count": 0,
            "anomaly_count": 0,
        })

print(f"\n{'='*80}")
print("WEEKLY SUMMARY:")
print(f"{'='*80}\n")
print(f"{'Date':<12} {'Day':<10} {'Mean':<9} {'Max':<9} {'P95':<9} {'Warn':<6} {'Anom':<6}")
print("-" * 80)

for r in results:
    if r["status"] == "OK":
        print(
            f"{r['date']:<12} {r['day_of_week']:<10} "
            f"{r['mean']:>8.4f}  {r['max']:>8.4f}  {r['p95']:>8.4f}  "
            f"{r['warning_count']:>5}  {r['anomaly_count']:>5}"
        )
    else:
        print(f"{r['date']:<12} {r['day_of_week']:<10} {r['status']}")

print(f"\n{'='*80}")

# Summary stats
ok_results = [r for r in results if r["status"] == "OK"]
if ok_results:
    all_means = [r["mean"] for r in ok_results]
    all_maxes = [r["max"] for r in ok_results]
    all_warnings = [r["warning_count"] for r in ok_results]
    all_anomalies = [r["anomaly_count"] for r in ok_results]

    print(f"\nWeek-level statistics:")
    print(f"  Avg score (mean):    {np.mean(all_means):.4f}")
    print(f"  Avg score (max):     {np.mean(all_maxes):.4f}")
    print(f"  Total warnings:      {sum(all_warnings)}")
    print(f"  Total anomalies:     {sum(all_anomalies)}")
    print(f"  Days with anomalies: {sum([1 for c in all_anomalies if c > 0])}/7")

print(f"\n{'='*80}\n")

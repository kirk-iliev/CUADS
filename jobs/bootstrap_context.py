#!/usr/bin/env python3
"""
Bootstrap the 24-hour rolling context for the streaming pipeline.

Queries the EPICS archiver for the last 24 hours of data for each PV,
aligns the data to the model's hourly grid, and saves the result to
data/streaming/context.npz.

Usage:
    python -m jobs.bootstrap_context                 # last 24 hours
    python -m jobs.bootstrap_context --hours 48      # last 48 hours (will trim to 24)
"""

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from utils.daq import get_pv, _merge_archiver_responses
from models.oneclass_gru import PV_NAMES, load_model, compute_anomaly_scores
from jobs.streaming_config import (
    MODEL_PATH,
    CONTEXT_FILE,
    STREAMING_DIR,
    CONTEXT_HOURS,
    STEP_SEC,
    SEQ_LEN,
)


def _parse_archiver_points(data):
    """Extract (t_sec, values) arrays from an archiver getData response."""
    points = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "data" in item:
                points.extend(item["data"])
    elif isinstance(data, dict) and "data" in data:
        points = data["data"]
    if not points:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    t_sec = np.array(
        [p["secs"] + p.get("nanos", 0) * 1e-9 for p in points], dtype=np.float64
    )
    vals = np.array([float(p["val"]) for p in points], dtype=np.float64)
    order = np.argsort(t_sec)
    return t_sec[order], vals[order]


def fetch_context(hours: int = CONTEXT_HOURS, pv_names=None, step_sec: float = STEP_SEC, seq_len: int = SEQ_LEN, start: datetime | None = None, end: datetime | None = None) -> dict:
    """
    Fetch data from the archiver and align to a time grid.

    Parameters
    ----------
    hours : int
        Hours of data to fetch from archiver (used if start/end not provided).
    pv_names : list, optional
        PV names to fetch; defaults to PV_NAMES.
    step_sec : float
        Time-grid resolution in seconds (e.g. 3600 for hourly, 60 for 1-minute).
        Should match the model's trained step_sec.
    seq_len : int
        Sequence length in timesteps. Context will be trimmed to this length.
    start : datetime, optional
        Start time (UTC). If provided with end, overrides hours parameter.
    end : datetime, optional
        End time (UTC). If provided with start, overrides hours parameter.

    Returns
    -------
    dict with keys ``t_sec``, ``X``, ``pv_names``, ``last_update``.
    ``X`` has shape (N, n_pvs) where N <= ``seq_len``.
    """
    if pv_names is None:
        pv_names = list(PV_NAMES)

    if start is None or end is None:
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(hours=hours)
    else:
        # Ensure timezone-aware
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

    # Fetch each PV in 6-hour chunks (archiver friendliness)
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pv_name in pv_names:
        print(f"  Fetching {pv_name} [{start.isoformat()} → {end.isoformat()}] ...")
        chunk_hours = 6
        t = start
        responses = []
        while t < end:
            c_end = min(t + timedelta(hours=chunk_hours), end)
            data, status = get_pv(pv_name, start=t, end=c_end, verbose=False)
            if status != 200:
                print(f"    ✗ HTTP {status} at {t.isoformat()}")
            elif data:
                responses.append(data)
            t = c_end

        if not responses:
            print(f"    ✗ No data for {pv_name}")
            continue

        merged = _merge_archiver_responses(responses)
        t_sec, vals = _parse_archiver_points(merged)
        series[pv_name] = (t_sec, vals)
        print(f"    ✓ {len(t_sec)} raw points")

    if not series:
        raise RuntimeError("No PV data returned from archiver — cannot bootstrap context")

    # Align to time grid with the specified resolution
    t_all = np.concatenate([s[0] for s in series.values()])
    t_min, t_max = t_all.min(), t_all.max()
    grid = np.arange(t_min, t_max, step_sec)
    n_pvs = len(pv_names)
    X = np.full((len(grid), n_pvs), np.nan, dtype=np.float64)

    for col, pv_name in enumerate(pv_names):
        if pv_name not in series:
            print(f"  ⚠ Missing {pv_name}, column will be NaN")
            continue
        t_sec, vals = series[pv_name]
        idx = np.searchsorted(t_sec, grid, side="right") - 1
        idx = np.clip(idx, 0, len(t_sec) - 1)
        X[:, col] = vals[idx]

    # Drop NaN/invalid rows
    mask = np.all(np.isfinite(X), axis=1)
    X = X[mask]
    grid = grid[mask]

    # Trim to last SEQ_LEN hours (model window)
    if len(grid) > SEQ_LEN:
        X = X[-SEQ_LEN:]
        grid = grid[-SEQ_LEN:]

    print(f"  Aligned context: {X.shape[0]} steps × {X.shape[1]} PVs (need {SEQ_LEN})")

    return {
        "t_sec": grid,
        "X": X.astype(np.float32),
        "pv_names": pv_names,
        "last_update": float(datetime.now(tz=timezone.utc).timestamp()),
    }


def save_context(ctx: dict, path: Path = CONTEXT_FILE):
    """Save context dict to compressed .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        t_sec=ctx["t_sec"],
        X=ctx["X"],
        pv_names=np.array(ctx["pv_names"], dtype=str),
        last_update=np.array([ctx["last_update"]]),
    )
    print(f"✓ Context saved → {path}  ({ctx['X'].shape[0]} steps)")


def load_context(path: Path = CONTEXT_FILE) -> dict:
    """Load a previously saved context.npz."""
    data = np.load(path, allow_pickle=False)
    return {
        "t_sec": data["t_sec"],
        "X": data["X"],
        "pv_names": list(data["pv_names"]),
        "last_update": float(data["last_update"][0]),
    }


def main():
    parser = argparse.ArgumentParser(description="Bootstrap context for streaming pipeline")
    parser.add_argument(
        "--hours", type=int, default=CONTEXT_HOURS,
        help=f"Hours of data to fetch from archiver (default: {CONTEXT_HOURS})",
    )
    parser.add_argument(
        "--replay-date",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Fetch 2 hours of data BEFORE this date as a pre-warm context for "
             "--replay-date in streaming_job. E.g. --replay-date 2026-03-07 "
             "fetches 2026-03-06 22:00 → 2026-03-07 00:00 UTC.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Explicit start datetime (UTC) for bootstrap. Overrides --hours. "
             "E.g. --start 2026-03-07",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        metavar="YYYY-MM-DD",
        help="Explicit end datetime (UTC) for bootstrap. Required with --start. "
             "E.g. --end 2026-03-08",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Path to model checkpoint (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    # Load model to extract step_sec and seq_len from its metadata
    print(f"Loading model from {args.model} …")
    model, meta = load_model(args.model, device="cpu")
    step_sec = float(meta.get("step_sec", STEP_SEC))
    seq_len = meta.get("seq_len", SEQ_LEN)

    # Determine start/end
    start_dt = None
    end_dt = None

    if args.replay_date:
        # Fetch exactly 2 hours before the replay day starts (UTC midnight of that date)
        end_dt = datetime.strptime(args.replay_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        start_dt = end_dt - timedelta(hours=2)
        print(
            f"Bootstrapping 2-hour pre-context for replay date {args.replay_date} …\n"
            f"  Fetching: {start_dt.isoformat()} → {end_dt.isoformat()} (UTC)"
        )
    elif args.start or args.end:
        if not (args.start and args.end):
            parser.error("--start and --end must both be provided together")
        start_dt = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        print(f"Bootstrapping context from {args.start} to {args.end} (UTC) …")
    else:
        print(f"Bootstrapping {args.hours}h context from archiver (current time) …")

    print(f"  Using model grid: step_sec={step_sec}s, seq_len={seq_len}")
    ctx = fetch_context(hours=args.hours, step_sec=step_sec, seq_len=seq_len, start=start_dt, end=end_dt)
    save_context(ctx)
    print("Done.")


if __name__ == "__main__":
    main()

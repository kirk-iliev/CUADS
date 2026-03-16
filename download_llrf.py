#!/usr/bin/env python3
"""
Download LLRF CapVoltageDivider PVs from the archiver and save to data/LLRF/.

PVs:
  LNRF:MOD1:CapVoltageDivider
  LNRF:MOD2:CapVoltageDivider

Downloads continuous (all points) data in daily chunks from Jan 2025 to now.

Usage:
    python download_llrf.py
    python download_llrf.py --hours 8760
"""

import argparse
import json
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

from tqdm import tqdm
from utils.daq import get_pv, _pv_to_filename, _merge_archiver_responses

PV_NAMES = [
    "LNRF:MOD1:CapVoltageDivider",
    "LNRF:MOD2:CapVoltageDivider",
]

CHUNK_HOURS = 24


def _day_chunks(start, end, chunk_hours=CHUNK_HOURS):
    """Yield (chunk_start, chunk_end) covering [start, end) in fixed-size chunks."""
    step = timedelta(hours=chunk_hours)
    t = start
    while t < end:
        yield t, min(t + step, end)
        t += step


def _normalize_response(data):
    """Handle archiver response: can be a dict with 'data' or a list of such dicts."""
    if not data:
        return None, 0
    if isinstance(data, dict) and data.get("data"):
        return data, len(data["data"])
    if isinstance(data, list):
        merged = _merge_archiver_responses([data])
        if isinstance(merged, list):
            n = sum(len(s.get("data") or []) for s in merged)
            payload = merged[0] if len(merged) == 1 else merged
        else:
            n = len(merged.get("data") or [])
            payload = merged
        return payload, n
    return None, 0


def download_one_pv(pv_name, start, end, out_dir):
    chunks = list(_day_chunks(start, end))
    print(f"Downloading {pv_name} continuously ({len(chunks)} daily chunks)...")

    responses = []
    for c_start, c_end in tqdm(chunks, desc=pv_name, unit=" day"):
        data, status = get_pv(pv_name, start=c_start, end=c_end, verbose=False)
        if status != 200:
            tqdm.write(f"HTTP {status} at {c_start.isoformat()}, stopping")
            break
        if data:
            responses.append(data)

    if not responses:
        print(f"  No data returned for {pv_name}")
        return

    merged = _merge_archiver_responses(responses)
    payload, n_points = _normalize_response(merged)
    if not payload or n_points == 0:
        print(f"  No data after merge for {pv_name}")
        return

    out_file = out_dir / f"{_pv_to_filename(pv_name)}.json"
    # Write to temp file first, then atomically move into place
    # This prevents corruption if the process is interrupted mid-dump
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=out_dir, delete=False, suffix=".tmp"
    ) as tmp_f:
        tmp_path = Path(tmp_f.name)
        try:
            json.dump(payload, tmp_f, indent=2)
        except Exception as e:
            tmp_path.unlink()  # Clean up temp file on error
            raise RuntimeError(f"Failed to write JSON for {pv_name}: {e}") from e
    # Atomic rename
    tmp_path.replace(out_file)
    print(f"  Saved {n_points} points to {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Download LLRF CapVoltageDivider PVs")
    parser.add_argument(
        "--hours", type=float,
        default=None,
        help="Hours of history (mutually exclusive with --start-date/--end-date)",
    )
    parser.add_argument(
        "--start-date", type=str, default=None, metavar="YYYY-MM-DD",
        help="Start date in UTC (e.g. 2026-01-01). Note: all times are UTC; PST = UTC-8.",
    )
    parser.add_argument(
        "--end-date", type=str, default=None, metavar="YYYY-MM-DD",
        help="End date in UTC, exclusive (e.g. 2026-02-05 stops before Feb 5 00:00 UTC).",
    )
    parser.add_argument("--out", type=str, default="./data/LLRF", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.start_date or args.end_date:
        if not (args.start_date and args.end_date):
            parser.error("--start-date and --end-date must be used together")
        start = datetime.strptime(args.start_date, "%Y-%m-%d")
        end   = datetime.strptime(args.end_date,   "%Y-%m-%d")
        print(f"Note: dates are interpreted as UTC midnight (PST = UTC-8).")
    elif args.hours is not None:
        end   = datetime.utcnow()
        start = end - timedelta(hours=args.hours)
    else:
        end   = datetime.utcnow()
        start = datetime(2024, 1, 1)
    start = start.replace(minute=0, second=0, microsecond=0)

    print(f"Time range: {start.isoformat()} to {end.isoformat()}")

    for pv_name in PV_NAMES:
        download_one_pv(pv_name, start, end, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()

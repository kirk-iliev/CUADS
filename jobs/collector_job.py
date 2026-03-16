#!/usr/bin/env python3
"""
Daily data collector for LLRF CapVoltageDivider PVs.

Fetches the previous day's data from the archiver appliance and saves it as a
single JSON file under data/daily/.

Designed to run as a cron job:
    0 2 * * * cd /path/to/project && python -m jobs.collector_job

Manual / testing usage (e.g. via SSH tunnel):
    python -m jobs.collector_job                         # yesterday
    python -m jobs.collector_job --date 2026-03-10       # specific date
    python -m jobs.collector_job --hours-back 48         # last 48h ending now
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

# Resolve project root so imports work when invoked via cron
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.daq import get_pv, _merge_archiver_responses
from models.oneclass_gru import PV_NAMES, pv_to_filename

CHUNK_HOURS = 24
DATA_DIR = PROJECT_ROOT / "data" / "daily"


def _day_chunks(start, end, chunk_hours=CHUNK_HOURS):
    """Yield (chunk_start, chunk_end) covering [start, end) in fixed-size chunks."""
    step = timedelta(hours=chunk_hours)
    t = start
    while t < end:
        yield t, min(t + step, end)
        t += step


def collect(start: datetime, end: datetime, out_dir: Path = DATA_DIR) -> Path:
    """
    Fetch PV data for [start, end) and save to a dated JSON file.

    Returns the path to the saved file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = start.strftime("%Y-%m-%d")
    out_file = out_dir / f"LLRF_{date_str}.json"

    print(f"Collecting {start.isoformat()} → {end.isoformat()} ...")

    all_pv_data = {}
    for pv_name in PV_NAMES:
        chunks = list(_day_chunks(start, end))
        responses = []
        for c_start, c_end in chunks:
            data, status = get_pv(pv_name, start=c_start, end=c_end, verbose=False)
            if status != 200:
                print(f"  ✗ {pv_name}: HTTP {status} at {c_start.isoformat()}")
                raise RuntimeError(
                    f"Failed to fetch {pv_name} (HTTP {status}) "
                    f"for chunk {c_start.isoformat()}"
                )
            if data:
                responses.append(data)

        if not responses:
            print(f"  ✗ {pv_name}: no data returned")
            raise RuntimeError(f"No archiver data for {pv_name}")

        merged = _merge_archiver_responses(responses)
        n_points = sum(
            len(s.get("data", []))
            for s in (merged if isinstance(merged, list) else [merged])
            if isinstance(s, dict)
        )
        all_pv_data[pv_name] = merged
        print(f"  ✓ {pv_name}: {n_points} points")

    # Atomic write via temp file
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=out_dir, delete=False, suffix=".tmp"
    ) as tmp_f:
        tmp_path = Path(tmp_f.name)
        json.dump(all_pv_data, tmp_f, indent=2)
    tmp_path.replace(out_file)

    print(f"✓ Saved → {out_file}")
    return out_file


def main():
    parser = argparse.ArgumentParser(description="LLRF daily data collector")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--date",
        type=str,
        default=None,
        help="Collect data for this date (YYYY-MM-DD). Fetches midnight-to-midnight UTC.",
    )
    group.add_argument(
        "--hours-back",
        type=float,
        default=None,
        help="Collect the last N hours ending now (useful for testing).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Output directory (default: {DATA_DIR})",
    )
    args = parser.parse_args()

    if args.date:
        day = datetime.strptime(args.date, "%Y-%m-%d")
        start = day.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
    elif args.hours_back:
        end = datetime.now()
        start = end - timedelta(hours=args.hours_back)
    else:
        # Default: yesterday midnight-to-midnight
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start = today - timedelta(days=1)
        end = today

    try:
        collect(start, end, out_dir=args.out_dir)
    except Exception as e:
        print(f"✗ Collection failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

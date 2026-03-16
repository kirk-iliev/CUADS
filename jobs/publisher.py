#!/usr/bin/env python3
"""
EPICS PV publisher for LLRF anomaly scores.

Reads a saved anomaly_scores JSON file and writes values to output PVs
using caproto's sync client (pure Python, no libca dependency).
Each write is a one-shot connect → write → disconnect — appropriate for
a cron job that runs once and exits.

PV publishing is always best-effort: failures are logged but never raise,
so the calling job can continue regardless of CA/IOC availability.

Intended PV layout (fill in with your controls group's naming convention):
  LNRF:MOD1:AnomalyScore:Max        ao   daily max anomaly score
  LNRF:MOD1:AnomalyScore:Mean       ao   daily mean anomaly score
  LNRF:MOD1:AnomalyScore:P95        ao   daily 95th-percentile anomaly score
  LNRF:MOD1:AnomalyScore:Waveform   waveform  per-sequence scores (~46 floats/day)
  LNRF:MOD2:AnomalyScore:Max        ao
  LNRF:MOD2:AnomalyScore:Mean       ao
  LNRF:MOD2:AnomalyScore:P95        ao
  LNRF:MOD2:AnomalyScore:Waveform   waveform
  LNRF:LLRF:AnomalyScore:LastUpdate char  ISO timestamp of last successful publish

Standalone republish usage:
    python -m jobs.publisher --results-file data/daily/anomaly_scores/anomaly_2026-03-11.json
    python -m jobs.publisher --date 2026-03-11
    python -m jobs.publisher --latest          # republish the most recent results file
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "data" / "daily" / "anomaly_scores"

log = logging.getLogger(__name__)

# ── PV name map ───────────────────────────────────────────────────────────────
# Replace these with your actual PV names once the IOC records are set up.
# Keyed by (channel_index, field) where channel_index maps to PV_NAMES order.
# Channel 0 = LNRF:MOD1:CapVoltageDivider
# Channel 1 = LNRF:MOD2:CapVoltageDivider

PV_MAP = {
    # Scalars
    "max":          "LNRF:LLRF:AnomalyScore:Max",     # TODO: replace
    "mean":         "LNRF:LLRF:AnomalyScore:Mean",    # TODO: replace
    "percentile_95":"LNRF:LLRF:AnomalyScore:P95",     # TODO: replace
    # Waveform (full sequence scores)
    "waveform":     "LNRF:LLRF:AnomalyScore:Waveform",# TODO: replace
    # String timestamp
    "last_update":  "LNRF:LLRF:AnomalyScore:LastUpdate", # TODO: replace
}


def _try_import_caproto():
    """
    Try to import caproto's sync client. Returns the module or None if unavailable.
    Logs a clear warning rather than crashing.
    """
    try:
        import caproto.sync.client as ca
        return ca
    except ImportError:
        log.warning(
            "caproto not installed — PV publishing disabled. "
            "Install with: pip install caproto"
        )
        return None


def publish(results: dict, dry_run: bool = False) -> bool:
    """
    Write anomaly score values to EPICS PVs.

    Parameters
    ----------
    results : dict
        Anomaly scores dict as written by inference_job.py.
    dry_run : bool
        If True, log what would be written but do not connect to CA.

    Returns
    -------
    bool
        True if all PV writes succeeded, False otherwise.
        Never raises — intended to be called in a fire-and-forget pattern.
    """
    writes = [
        (PV_MAP["max"],            results["max"]),
        (PV_MAP["mean"],           results["mean"]),
        (PV_MAP["percentile_95"],  results["percentile_95"]),
        (PV_MAP["waveform"],       results["scores"]),
        (PV_MAP["last_update"],    datetime.now().strftime("%Y-%m-%d %H:%M UTC")),
    ]

    if dry_run:
        log.info("Dry run — would publish:")
        for pv_name, value in writes:
            log.info(f"  {pv_name} = {value!r}")
        return True

    ca = _try_import_caproto()
    if ca is None:
        return False

    success = True
    for pv_name, value in writes:
        try:
            # caproto sync client: one-shot connect → write → disconnect.
            # notify=True requests a WriteNotify (ca_put_callback) so we know
            # the IOC acknowledged the write before returning.
            ca.write(pv_name, value, notify=True, timeout=5.0)
            log.info(f"  ✓ {pv_name}")
        except Exception as e:
            log.warning(f"  ✗ {pv_name}: {e}")
            success = False

    return success


def publish_from_file(results_file: Path, dry_run: bool = False) -> bool:
    """Load a results JSON and publish its contents. Returns success bool."""
    with open(results_file) as f:
        results = json.load(f)
    log.info(f"Publishing from {results_file} ...")
    return publish(results, dry_run=dry_run)


def try_publish(results: dict, dry_run: bool = False) -> None:
    """
    Best-effort publish wrapper for use inside inference_job.
    Logs outcome but never raises or affects the caller's exit code.
    """
    try:
        ok = publish(results, dry_run=dry_run)
        if ok:
            log.info("PV publish succeeded.")
        else:
            log.warning(
                "PV publish completed with errors (IOC unreachable or caproto not installed). "
                "Results are still saved to JSON — republish later with: "
                "python -m jobs.publisher --latest"
            )
    except Exception as e:
        log.warning(
            f"PV publish raised an unexpected error: {e}. "
            "Results are still saved to JSON."
        )


def _latest_results_file() -> Path | None:
    files = sorted(RESULTS_DIR.glob("anomaly_*.json"))
    return files[-1] if files else None


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Publish saved anomaly scores to EPICS PVs"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--results-file",
        type=Path,
        help="Path to a specific anomaly_*.json results file.",
    )
    group.add_argument(
        "--date",
        type=str,
        help="Publish results for this date (YYYY-MM-DD).",
    )
    group.add_argument(
        "--latest",
        action="store_true",
        help="Publish the most recently saved results file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be written without connecting to CA.",
    )
    args = parser.parse_args()

    if args.results_file:
        results_file = args.results_file.resolve()
    elif args.date:
        results_file = RESULTS_DIR / f"anomaly_{args.date}.json"
    else:
        results_file = _latest_results_file()
        if results_file is None:
            print(f"No results files found in {RESULTS_DIR}", file=sys.stderr)
            sys.exit(1)

    if not results_file.exists():
        print(f"Results file not found: {results_file}", file=sys.stderr)
        sys.exit(1)

    ok = publish_from_file(results_file, dry_run=args.dry_run)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

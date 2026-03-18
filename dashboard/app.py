#!/usr/bin/env python3
"""
Minimal Flask dashboard for live LLRF anomaly scores.

Serves an HTML page that auto-refreshes via JavaScript and a JSON API
endpoint that reads the latest JSONL results.

Usage::

    python -m dashboard.app                      # default port 5000
    python -m dashboard.app --port 8080          # custom port

The dashboard is read-only — it simply tails the results JSONL files
written by the streaming daemon.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, render_template, request

from jobs.streaming_config import (
    RESULTS_DIR,
    INDEX_FILE,
    CONTEXT_FILE,
    DASHBOARD_HOST,
    DASHBOARD_PORT,
    SEQ_LEN,
    STEP_SEC,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tail_jsonl(filepath: Path, n: int = 100) -> list[dict]:
    """Read the last ``n`` lines of a JSONL file and return parsed dicts."""
    if not filepath.exists():
        return []
    try:
        with open(filepath, "r") as f:
            lines = f.readlines()
        records = []
        for line in lines[-n:]:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records
    except Exception:
        return []


def _current_results_file() -> Path | None:
    """Find the most recent results JSONL file."""
    today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    today_file = RESULTS_DIR / f"anomaly_scores_{today}.jsonl"
    if today_file.exists():
        return today_file
    # Fallback: find the newest file
    files = sorted(RESULTS_DIR.glob("anomaly_scores_*.jsonl"))
    return files[-1] if files else None


def _load_index() -> dict | None:
    if INDEX_FILE.exists():
        try:
            with open(INDEX_FILE) as f:
                return json.load(f)
        except Exception:
            return None
    return None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/latest")
def api_latest():
    """Return the most recent N anomaly scores as JSON."""
    n = request.args.get("n", 100, type=int)
    n = min(n, 10000)

    results_file = _current_results_file()
    if results_file is None:
        return jsonify({"error": "No results files found", "records": []})

    records = _tail_jsonl(results_file, n=n)
    return jsonify({
        "file": results_file.name,
        "count": len(records),
        "records": records,
    })


@app.route("/api/status")
def api_status():
    """Return system status: context freshness, file info, etc."""
    import numpy as np

    status = {
        "context_exists": CONTEXT_FILE.exists(),
        "context_age_sec": None,
        "context_steps": None,
        "seq_len": SEQ_LEN,
        "step_sec": STEP_SEC,
        "context_hours": round(SEQ_LEN * STEP_SEC / 3600, 1),
        "results_dir": str(RESULTS_DIR),
        "current_file": None,
        "index": None,
        "server_time": datetime.now(tz=timezone.utc).isoformat(),
    }

    if CONTEXT_FILE.exists():
        try:
            data = np.load(CONTEXT_FILE, allow_pickle=False)
            last_update = float(data["last_update"][0])
            status["context_age_sec"] = round(datetime.utcnow().timestamp() - last_update, 1)
            status["context_steps"] = int(data["X"].shape[0])
        except Exception:
            pass

    rf = _current_results_file()
    if rf:
        status["current_file"] = rf.name

    status["index"] = _load_index()

    return jsonify(status)


@app.route("/api/history")
def api_history():
    """
    Return anomaly scores for a date range.

    Query params:
        date  – single day (YYYY-MM-DD)
        start – start date
        end   – end date
        n     – max records (default 5000)
    """
    n = request.args.get("n", 5000, type=int)
    date = request.args.get("date")
    start = request.args.get("start")
    end = request.args.get("end")

    files_to_read = []
    if date:
        fp = RESULTS_DIR / f"anomaly_scores_{date}.jsonl"
        if fp.exists():
            files_to_read.append(fp)
    elif start and end:
        for fp in sorted(RESULTS_DIR.glob("anomaly_scores_*.jsonl")):
            # Extract date from filename
            name_date = fp.stem.replace("anomaly_scores_", "")
            if start <= name_date <= end:
                files_to_read.append(fp)
    else:
        rf = _current_results_file()
        if rf:
            files_to_read.append(rf)

    records = []
    for fp in files_to_read:
        records.extend(_tail_jsonl(fp, n=n))
        if len(records) >= n:
            records = records[-n:]
            break

    return jsonify({"count": len(records), "records": records})


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LLRF anomaly dashboard")
    parser.add_argument("--host", default=DASHBOARD_HOST)
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    log.info("Starting dashboard on http://%s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

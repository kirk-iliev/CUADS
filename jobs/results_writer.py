"""
Thread-safe JSONL results writer with daily file rotation and index management.

Used by streaming_job.py to persist anomaly scores to disk without blocking
the inference loop.
"""

import json
import logging
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path

from jobs.streaming_config import RESULTS_DIR, INDEX_FILE

log = logging.getLogger(__name__)


def _today_filename() -> str:
    """Return the results filename for the current UTC day."""
    return f"anomaly_scores_{datetime.now(tz=timezone.utc).strftime('%Y-%m-%d')}.jsonl"


def _update_index(results_dir: Path, index_path: Path):
    """
    Rebuild the index.json from all .jsonl files in the results directory.

    Reads the first and last line of each file to get the time range.
    """
    files_info = []
    for fp in sorted(results_dir.glob("anomaly_scores_*.jsonl")):
        try:
            size = fp.stat().st_size
            line_count = 0
            first_ts = last_ts = None
            with open(fp, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    line_count += 1
                    try:
                        obj = json.loads(line)
                        ts = obj.get("timestamp")
                        if first_ts is None:
                            first_ts = ts
                        last_ts = ts
                    except json.JSONDecodeError:
                        continue
            files_info.append({
                "filename": fp.name,
                "start_timestamp": first_ts,
                "end_timestamp": last_ts,
                "line_count": line_count,
                "size_bytes": size,
            })
        except Exception as exc:
            log.warning("Failed to index %s: %s", fp.name, exc)

    current = _today_filename()
    index = {
        "current_file": current,
        "files": files_info,
        "last_updated": datetime.now(tz=timezone.utc).isoformat(),
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)


class ResultsWriter:
    """
    Receives anomaly-score dicts via a queue and appends them to daily JSONL
    files.  Runs as a daemon thread.

    Usage::

        writer = ResultsWriter()
        writer.start()
        writer.put({"timestamp": "...", "anomaly_score": 0.034})
        ...
        writer.stop()
    """

    def __init__(
        self,
        results_dir: Path = RESULTS_DIR,
        index_path: Path = INDEX_FILE,
        index_update_every: int = 10,
    ):
        self.results_dir = results_dir
        self.index_path = index_path
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self._queue: queue.Queue = queue.Queue(maxsize=500)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._index_update_every = index_update_every
        self._writes_since_index = 0

    # ── public API ────────────────────────────────────────────────────────

    def start(self):
        self._thread = threading.Thread(target=self._run, name="results-writer", daemon=True)
        self._thread.start()
        log.info("ResultsWriter started  → %s", self.results_dir)

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        log.info("ResultsWriter stopped")

    def put(self, result: dict):
        """Enqueue a result dict.  Non-blocking; drops silently if queue full."""
        try:
            self._queue.put_nowait(result)
        except queue.Full:
            log.warning("Results queue full — dropping result")

    # ── worker loop ───────────────────────────────────────────────────────

    def _run(self):
        while not self._stop_event.is_set():
            try:
                result = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                self._append(result)
            except Exception:
                log.exception("Failed to write result")

        # Drain remaining items on shutdown
        while not self._queue.empty():
            try:
                result = self._queue.get_nowait()
                self._append(result)
            except queue.Empty:
                break
            except Exception:
                log.exception("Failed to write result during drain")

    def _append(self, result: dict):
        filename = _today_filename()
        filepath = self.results_dir / filename
        with open(filepath, "a") as f:
            f.write(json.dumps(result, default=str) + "\n")

        self._writes_since_index += 1
        if self._writes_since_index >= self._index_update_every:
            self._writes_since_index = 0
            try:
                _update_index(self.results_dir, self.index_path)
            except Exception:
                log.exception("Failed to update index")

"""
Shared configuration for the streaming anomaly-detection pipeline.

All paths are relative to PROJECT_ROOT so both the daemon and the
dashboard can import the same constants.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "data" / "LLRF_Golden_Week" / "results" / "llrf_1min_4hr_gru_golden.pt"

STREAMING_DIR = PROJECT_ROOT / "data" / "streaming"
CONTEXT_FILE = STREAMING_DIR / "context.npz"
RESULTS_DIR = STREAMING_DIR / "results"
INDEX_FILE = RESULTS_DIR / "index.json"

# ── Timing ────────────────────────────────────────────────────────────────────

COLLECTION_INTERVAL_SEC = 10       # how often we query the archiver
ARCHIVER_QUERY_WINDOW_SEC = 15     # query [now-15s : now] for safety margin
CONTEXT_HOURS = 4                  # rolling context window (seq_len * step_sec = 60 * 60s = 4h)
CONTEXT_SAVE_INTERVAL_SEC = 300    # save context.npz to disk every 5 min

# ── Model (filled from checkpoint at runtime, defaults here for reference) ───

STEP_SEC = 60.0      # time-grid resolution (1 minute)
SEQ_LEN = 240       # sequence length in timesteps (60 minutes at 1min grid)

# ── Dashboard ─────────────────────────────────────────────────────────────────

DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = 5000

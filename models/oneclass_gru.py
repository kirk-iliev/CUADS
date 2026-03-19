"""
Shared module: GRU One-Class model, data utilities, and inference engine.

Used by the training script (train_oneclass_llrf.py), the streaming daemon
(jobs/streaming_job.py), and offline analysis utilities.
"""

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ── PV list (single source of truth) ─────────────────────────────────────────

PV_NAMES = [
    "LNRF:MOD1:CapVoltageDivider",
    "LNRF:MOD2:CapVoltageDivider",
]


# ── Filename helper ───────────────────────────────────────────────────────────

def pv_to_filename(pv_name: str) -> str:
    """Sanitize a PV name for use as a filename component."""
    return re.sub(r'[^\w\-.]', '_', pv_name)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_pv_json(filepath: Path):
    """Load a PV archive JSON and return (t_sec, values) as numpy arrays."""
    with open(filepath) as f:
        try:
            root = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Corrupted JSON file '{filepath}': {e}\n"
                f"  → Delete it and re-run download_llrf.py to fetch fresh data."
            ) from e

    points = []
    if isinstance(root, list):
        for item in root:
            if isinstance(item, dict) and "data" in item:
                points.extend(item["data"])
    elif isinstance(root, dict) and "data" in root:
        points = root["data"]
    else:
        raise ValueError(f"Unexpected JSON structure in {filepath}")

    if not points:
        raise ValueError(f"No data points in {filepath}")

    t_sec = np.array(
        [p["secs"] + p.get("nanos", 0) * 1e-9 for p in points], dtype=np.float64
    )
    vals = np.array([float(p["val"]) for p in points], dtype=np.float64)

    order = np.argsort(t_sec)
    return t_sec[order], vals[order]


def load_daily_json(filepath: Path):
    """
    Load a daily collection JSON (keyed by PV name) and return
    {pv_name: (t_sec, values)} for each PV.

    The daily JSON format written by collector_job.py is:
      { "LNRF:MOD1:CapVoltageDivider": [{"meta": ..., "data": [...]}], ... }
    """
    with open(filepath) as f:
        root = json.load(f)

    series = {}
    for pv_name, pv_data in root.items():
        points = []
        if isinstance(pv_data, list):
            for item in pv_data:
                if isinstance(item, dict) and "data" in item:
                    points.extend(item["data"])
        elif isinstance(pv_data, dict) and "data" in pv_data:
            points = pv_data["data"]

        if not points:
            continue

        t_sec = np.array(
            [p["secs"] + p.get("nanos", 0) * 1e-9 for p in points], dtype=np.float64
        )
        vals = np.array([float(p["val"]) for p in points], dtype=np.float64)
        order = np.argsort(t_sec)
        series[pv_name] = (t_sec[order], vals[order])

    return series


def build_aligned_matrix(
    data_dir: Path,
    step_sec: float = 3600.0,
    min_value: float = 200.0,
    pv_names=None,
    source="archive",
    daily_file: Path = None,
):
    """
    Load PV data, align to a uniform time grid, return (X, t_sec, pv_names).

    Parameters
    ----------
    data_dir : Path
        Directory containing per-PV JSON files (used when source="archive").
    step_sec : float
        Time grid resolution in seconds.
    min_value : float
        Drop rows where any PV value < this.
    pv_names : list[str] or None
        Override the default PV list.
    source : str
        "archive" – read per-PV files from data_dir (original workflow).
        "daily"   – read a single daily collection JSON (daily job workflow).
    daily_file : Path or None
        Path to the daily JSON file (required when source="daily").
    """
    if pv_names is None:
        pv_names = PV_NAMES

    # Load raw series
    if source == "daily":
        if daily_file is None:
            raise ValueError("daily_file is required when source='daily'")
        series = load_daily_json(daily_file)
    else:
        series = {}
        for pv_name in pv_names:
            fp = data_dir / f"{pv_to_filename(pv_name)}.json"
            if not fp.exists():
                raise FileNotFoundError(f"Missing {fp}. Run download_llrf.py first.")
            t, v = load_pv_json(fp)
            series[pv_name] = (t, v)

    for pv_name in pv_names:
        if pv_name not in series:
            raise ValueError(f"PV {pv_name} not found in data")
        t, v = series[pv_name]
        print(f"  {pv_name}: {len(t)} points, range {t.min():.0f}–{t.max():.0f}")

    t_all = np.concatenate([s[0] for s in series.values()])
    t_min, t_max = t_all.min(), t_all.max()

    grid = np.arange(t_min, t_max, step_sec)
    n_steps = len(grid)
    n_pvs = len(pv_names)
    X = np.full((n_steps, n_pvs), np.nan, dtype=np.float64)

    for col, pv_name in enumerate(pv_names):
        t, v = series[pv_name]
        idx = np.searchsorted(t, grid, side="right") - 1
        idx = np.clip(idx, 0, len(t) - 1)
        X[:, col] = v[idx]

    mask_finite = np.all(np.isfinite(X), axis=1)
    mask_above = np.all(X >= min_value, axis=1)
    mask = mask_finite & mask_above
    n_dropped_nan = (~mask_finite).sum()
    n_dropped_low = (mask_finite & ~mask_above).sum()
    X = X[mask]
    grid = grid[mask]
    print(
        f"  Aligned matrix: {X.shape[0]} steps x {X.shape[1]} PVs "
        f"(step={step_sec}s, dropped {n_dropped_nan} NaN rows, "
        f"{n_dropped_low} rows with value < {min_value})"
    )

    return X.astype(np.float32), grid, pv_names


# ── Sequences ─────────────────────────────────────────────────────────────────

def build_sequences(X, t_sec, seq_len, stride=1):
    n_steps = X.shape[0]
    n_samples = max(0, (n_steps - seq_len) // stride + 1)
    if n_samples == 0:
        raise ValueError(f"seq_len={seq_len} too large for n_steps={n_steps}")

    seqs = np.zeros((n_samples, seq_len, X.shape[1]), dtype=np.float32)
    t_center = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        s = i * stride
        seq = X[s : s + seq_len].copy()

        # --- Sequence-Relative Normalization ---
        # Calculate the baseline using the median of the first 10 minutes
        # (median ignores brief 1-minute noise spikes)
        baseline = np.median(seq[:10], axis=0)

        # Subtract the baseline so the sequence always starts around 0.0
        seq = seq - baseline
        # ------------------------------------------------

        seqs[i] = seq
        t_center[i] = t_sec[s + seq_len // 2]

    return seqs, t_center


# ── Model ─────────────────────────────────────────────────────────────────────

class GRUOneClass(nn.Module):
    def __init__(
        self, input_dim, latent_dim=8, hidden_size=32, num_layers=2, dropout=0.0
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bias=False,
        )
        self.fc = nn.Linear(hidden_size, latent_dim, bias=False)
        # Center is a fixed buffer, not a learnable parameter.
        # It is set once after the warm-up forward pass in train_model().
        # Keeping it non-trainable prevents the trivial collapse solution
        # where both z and center drift to zero together.
        self.register_buffer("center", torch.zeros(latent_dim))

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])


def one_class_loss(z, center):
    return (z - center.unsqueeze(0)).pow(2).sum(dim=1).mean()


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(
    seqs,
    latent_dim=8,
    hidden_size=32,
    num_layers=2,
    epochs=60,
    batch_size=128,
    lr=1e-3,
    device="cpu",
):
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device(device)
    n_samples, seq_len, input_dim = seqs.shape

    dataset = TensorDataset(torch.from_numpy(seqs))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = GRUOneClass(input_dim, latent_dim, hidden_size, num_layers).to(device)

    # ── Warm-up: initialise center as mean of encoder outputs ────────────
    # This is the standard Deep SVDD initialisation.  Without it the center
    # stays at zero and the network collapses (maps all inputs to zero so
    # |z - center| = 0 trivially, giving zero gradient signal).
    print("  Initialising center from warm-up forward pass …")
    model.eval()
    z_list = []
    with torch.no_grad():
        for (batch,) in loader:
            z_list.append(model(batch.to(device)))
    center_init = torch.cat(z_list, dim=0).mean(dim=0)
    # Guard: if the init center is very close to zero (can happen when
    # sequence-relative normalisation produces near-zero inputs feeding a
    # bias=False network), add a tiny per-dimension random perturbation so
    # the center is not exactly at the origin and gradients are non-degenerate.
    #
    # IMPORTANT: Do NOT use a constant offset (e.g. + 0.1) here.  Adding 0.1
    # to every latent dimension places the center at norm ≈ 0.1·√latent_dim
    # (≈ 0.28 for latent_dim=8), which a bias-free network processing
    # near-zero baseline-subtracted inputs can never reach.  Training then
    # stalls with anomaly scores stuck at 0.2–0.3 instead of 0.003–0.005.
    if center_init.norm() < 0.01:
        center_init = center_init + torch.randn_like(center_init) * 0.001
    model.center.copy_(center_init)
    print(f"  Center initialised (norm={center_init.norm().item():.6f})")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"loss": []}
    for epoch in range(epochs):
        model.train()
        total_loss, n_batches = 0.0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            z = model(batch)
            loss = one_class_loss(z, model.center)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg = total_loss / n_batches
        history["loss"].append(avg)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs}  loss={avg:.6f}")

    return model, history


# ── Inference helpers ─────────────────────────────────────────────────────────

def encode_all(model, seqs, device, batch_size=256):
    """Encode all sequences and return latent vectors as numpy array."""
    model.eval()
    latents = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = torch.from_numpy(seqs[i : i + batch_size]).float().to(device)
            latents.append(model(batch).cpu().numpy())
    return np.vstack(latents)


def load_model(checkpoint_path, device="cpu"):
    """
    Load a saved checkpoint and return (model, metadata).

    metadata keys: input_dim, seq_len, latent_dim, hidden_size, num_layers,
                   pv_names, norm_mean, norm_std
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GRUOneClass(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt["num_layers"],
    )
    # strict=False lets old checkpoints that stored center as an nn.Parameter
    # load into new models where it is a registered buffer.
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if unexpected:
        import logging
        logging.getLogger(__name__).warning("Unexpected keys in checkpoint: %s", unexpected)
    # If center was missing from the checkpoint (very old format), it stays zeros
    # — the model will have collapsed behaviour until retrained.
    model = model.to(device)
    model.eval()

    meta = {k: ckpt[k] for k in ckpt if k != "model_state"}
    return model, meta


def compute_anomaly_scores(model, seqs, device="cpu"):
    """
    Run inference on sequences and return anomaly-score dict.

    Returns dict with keys: scores (list[float]), max, mean, percentile_95.
    """
    Z = encode_all(model, seqs, device)
    center_np = model.center.detach().cpu().numpy()
    dist = np.linalg.norm(Z - center_np, axis=1)

    return {
        "scores": dist.tolist(),
        "max": float(dist.max()),
        "mean": float(dist.mean()),
        "percentile_95": float(np.percentile(dist, 95)),
    }

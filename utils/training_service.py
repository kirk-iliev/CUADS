import json
import numpy as np
import torch
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from models.oneclass_gru import (
    build_aligned_matrix,
    build_sequences,
    train_model,
    encode_all,
    pv_to_filename
)
from utils.daq import get_pv, _merge_archiver_responses

def _day_chunks(start, end):
    """Yield (chunk_start, chunk_end) covering [start, end) in 24h chunks."""
    step = timedelta(hours=24)
    t = start
    while t < end:
        yield t, min(t + step, end)
        t += step

def download_instance_data(pvs, start_dt, end_dt, out_dir):
    """Download data for a set of PVs in daily chunks, mirroring download_llrf.py logic."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for pv_name in pvs:
        out_file = out_dir / f"{pv_to_filename(pv_name)}.json"
        if out_file.exists():
            print(f"  {pv_name} already exists, skipping download.")
            continue

        print(f"  Downloading {pv_name}...")
        chunks = list(_day_chunks(start_dt, end_dt))
        responses = []
        for c_start, c_end in tqdm(chunks, desc=pv_name[:20], unit="day", leave=False):
            data, status = get_pv(pv_name, start=c_start, end=c_end, verbose=False)
            if status == 200 and data:
                responses.append(data)
            elif status != 200:
                print(f"    Warning: HTTP {status} at {c_start}")

        if not responses:
            print(f"    No data found for {pv_name}")
            continue

        merged = _merge_archiver_responses(responses)
        # Handle the structure returned by _merge_archiver_responses
        if isinstance(merged, list) and len(merged) == 1:
            payload = merged[0]
        else:
            payload = merged

        with tempfile.NamedTemporaryFile(mode="w", dir=out_dir, delete=False, suffix=".tmp") as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_path = Path(tmp.name)
        tmp_path.replace(out_file)

def run_training_for_instance(instance_config, base_data_dir=None):
    """
    Full training pipeline for a single instance configuration.
    """
    name = instance_config["instance_name"]
    t_cfg = instance_config["training"]
    pvs = instance_config["pvs"]
    
    if base_data_dir is None:
        base_data_dir = Path("data") / "training" / name
    else:
        base_data_dir = Path(base_data_dir) / name
    
    # 1. Download data
    print(f"[{name}] Preparing training data for range {t_cfg['start_date']} to {t_cfg['end_date']}...")
    
    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("America/Los_Angeles")
    
    # Force the query to use local Berkeley midnight by interpreting config strings as PST/PDT
    start_dt = datetime.fromisoformat(t_cfg["start_date"]).replace(tzinfo=LOCAL_TZ)
    end_dt = datetime.fromisoformat(t_cfg["end_date"]).replace(tzinfo=LOCAL_TZ)
    
    download_instance_data(pvs, start_dt, end_dt, base_data_dir)
    
    # 2. Align & Sequence
    print(f"[{name}] Aligning data and building sequences...")
    # build_aligned_matrix looks for PV_NAME.json in the directory
    X, t_sec, pv_names = build_aligned_matrix(
        base_data_dir, 
        step_sec=t_cfg["step_sec"], 
        min_value=t_cfg["min_value"],
        pv_names=pvs
    )
    
    # Normalization with std_clamp
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std = np.maximum(std, t_cfg.get("std_clamp", 0.1))
    X_norm = ((X - mean) / std).astype(np.float32)
    
    stride = t_cfg.get("stride", t_cfg["seq_len"] // 2)
    seqs, t_center = build_sequences(X_norm, t_sec, t_cfg["seq_len"], stride=stride)
    
    # 3. Train
    print(f"[{name}] Training One-Class GRU...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_params = t_cfg["model_params"]
    model, history = train_model(
        seqs,
        latent_dim=m_params["latent_dim"],
        hidden_size=m_params["hidden_size"],
        num_layers=m_params["num_layers"],
        epochs=m_params["epochs"],
        batch_size=m_params.get("batch_size", 128),
        lr=m_params["lr"],
        device=device
    )
    
    # 4. Calibrate thresholds
    print(f"[{name}] Calibrating thresholds...")
    Z_train = encode_all(model, seqs, device)
    center_np = model.center.detach().cpu().numpy()
    train_scores = np.linalg.norm(Z_train - center_np, axis=1)
    
    score_stats = {
        "max": float(train_scores.max()),
        "p99": float(np.percentile(train_scores, 99)),
        "mean": float(train_scores.mean()),
    }
    
    i_cfg = instance_config["inference"]
    threshold_warning = score_stats["max"] * i_cfg["threshold_scale_warning"]
    threshold_anomaly = score_stats["max"] * i_cfg["threshold_scale_anomaly"]
    
    # 5. Save checkpoint
    checkpoint_path = Path(instance_config["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        "model_state": model.state_dict(),
        "input_dim": len(pvs),
        "seq_len": t_cfg["seq_len"],
        "step_sec": t_cfg["step_sec"],
        "latent_dim": m_params["latent_dim"],
        "hidden_size": m_params["hidden_size"],
        "num_layers": m_params["num_layers"],
        "pv_names": pvs,
        "norm_mean": mean,
        "norm_std": std,
        "score_stats": score_stats,
        "threshold_warning": threshold_warning,
        "threshold_anomaly": threshold_anomaly,
    }, checkpoint_path)
    
    print(f"[{name}] Checkpoint saved to {checkpoint_path}")
    return checkpoint_path

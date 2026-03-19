#!/usr/bin/env python3
"""
One-class GRU anomaly detection on LLRF CapVoltageDivider PVs.

Loads LNRF:MOD1:CapVoltageDivider and LNRF:MOD2:CapVoltageDivider from
data/LLRF/, trains a Deep SVDD–style GRU encoder, and produces:
  - Anomaly score (distance to center) over time
  - PCA / t-SNE of the latent embedding colored by time
  - Training loss curve

Usage:
    python train_oneclass_llrf.py
    python train_oneclass_llrf.py --epochs 50 --latent-dim 8
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Import shared model, data utilities, and training code from models/
from models.oneclass_gru import (
    PV_NAMES,
    pv_to_filename as _pv_to_filename,
    load_pv_json,
    build_aligned_matrix,
    build_sequences,
    GRUOneClass,
    one_class_loss,
    train_model,
    encode_all,
)


# ──────────────────── Visualization ────────────────────

def _to_dt(t_sec):
    return [datetime.fromtimestamp(float(s), tz=timezone.utc) for s in t_sec]


def plot_all(model, seqs, t_center, X_raw, t_sec_raw, pv_names, out_dir, device):
    Z = encode_all(model, seqs, device)
    t_dt = _to_dt(t_center)
    center_np = model.center.detach().cpu().numpy()
    dist = np.linalg.norm(Z - center_np, axis=1)

    # 1) Raw signals
    t_raw_dt = _to_dt(t_sec_raw)
    fig, axes = plt.subplots(len(pv_names), 1, figsize=(14, 3 * len(pv_names)), sharex=True)
    if len(pv_names) == 1:
        axes = [axes]
    for i, name in enumerate(pv_names):
        axes[i].plot(t_raw_dt, X_raw[:, i], linewidth=0.5, alpha=0.9)
        axes[i].set_ylabel(name.split(":")[-1])
        axes[i].set_title(name)
        axes[i].grid(alpha=0.3)
    axes[-1].set_xlabel("Time (UTC)")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_dir / "llrf_raw_signals.png", dpi=150)
    plt.close()
    print(f"  Saved llrf_raw_signals.png")

    # 2) Anomaly score (distance to center) over time
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t_dt, dist, linewidth=0.6, alpha=0.9, color="C1")
    q95 = np.percentile(dist, 95)
    ax.axhline(q95, color="red", linestyle="--", linewidth=0.8, label=f"95th percentile ({q95:.3f})")
    ax.fill_between(t_dt, 0, dist, where=dist > q95, color="red", alpha=0.25)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("‖z − c‖")
    ax.set_title("LLRF one-class GRU: anomaly score (distance to center)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_dir / "llrf_anomaly_score.png", dpi=150)
    plt.close()
    print(f"  Saved llrf_anomaly_score.png")

    # 3) Anomaly score + raw signals (stacked)
    fig, axes = plt.subplots(len(pv_names) + 1, 1, figsize=(14, 3 * (len(pv_names) + 1)), sharex=True)
    for i, name in enumerate(pv_names):
        axes[i].plot(t_raw_dt, X_raw[:, i], linewidth=0.5, alpha=0.8)
        axes[i].set_ylabel(name.split(":")[-1])
        axes[i].set_title(name)
        axes[i].grid(alpha=0.3)
    axes[-1].plot(t_dt, dist, linewidth=0.6, color="C1")
    axes[-1].axhline(q95, color="red", linestyle="--", linewidth=0.8)
    axes[-1].fill_between(t_dt, 0, dist, where=dist > q95, color="red", alpha=0.25)
    axes[-1].set_ylabel("‖z − c‖")
    axes[-1].set_title("Anomaly score")
    axes[-1].set_xlabel("Time (UTC)")
    axes[-1].grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_dir / "llrf_signals_and_anomaly.png", dpi=150)
    plt.close()
    print(f"  Saved llrf_signals_and_anomaly.png")

    # 4) PCA of latent embedding colored by time
    if Z.shape[1] >= 2:
        pca = PCA(n_components=2)
        Z_pca = pca.fit_transform(Z)
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=mdates.date2num(t_dt),
                        cmap="viridis", s=10, alpha=0.7)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.ax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
        cbar.ax.set_ylabel("Time (UTC)")
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
        ax.set_title("LLRF one-class GRU: PCA of embedding")
        plt.tight_layout()
        plt.savefig(out_dir / "llrf_embedding_pca.png", dpi=150)
        plt.close()
        print(f"  Saved llrf_embedding_pca.png")

    # 5) PCA colored by anomaly score
    if Z.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=dist, cmap="hot_r", s=10, alpha=0.7)
        plt.colorbar(sc, ax=ax, label="‖z − c‖")
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
        ax.set_title("LLRF embedding PCA colored by anomaly score")
        plt.tight_layout()
        plt.savefig(out_dir / "llrf_embedding_pca_anomaly.png", dpi=150)
        plt.close()
        print(f"  Saved llrf_embedding_pca_anomaly.png")

    # 6) t-SNE
    n_tsne = min(len(Z), 3000)
    if n_tsne < len(Z):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(Z), n_tsne, replace=False)
        Z_sub, t_sub = Z[idx], t_center[idx]
    else:
        Z_sub, t_sub = Z, t_center
    perp = min(30.0, n_tsne - 1)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
    Z_tsne = tsne.fit_transform(Z_sub)
    t_tsne_dt = _to_dt(t_sub)

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(Z_tsne[:, 0], Z_tsne[:, 1], c=mdates.date2num(t_tsne_dt),
                    cmap="viridis", s=12, alpha=0.8)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.ax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    cbar.ax.set_ylabel("Time (UTC)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"LLRF one-class GRU: t-SNE (n={n_tsne})")
    plt.tight_layout()
    plt.savefig(out_dir / "llrf_embedding_tsne.png", dpi=150)
    plt.close()
    print(f"  Saved llrf_embedding_tsne.png")

    return Z, dist


# ──────────────────── Main ────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="One-class GRU anomaly detection on LLRF CapVoltageDivider PVs"
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with PV JSONs (default: data/LLRF)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: data/LLRF/results)")
    parser.add_argument("--out-name", type=str, default="llrf_oneclass_gru.pt", help="Checkpoint filename (default: llrf_oneclass_gru.pt)")
    parser.add_argument("--step-sec", type=float, default=3600.0, help="Time grid step in seconds (default: 3600 = 1h)")
    parser.add_argument("--seq-len", type=int, default=24, help="Sliding window length in timesteps (default: 24 = 1 day at 1h grid)")
    parser.add_argument("--stride", type=int, default=None, help="Window stride (default: seq_len // 2)")
    parser.add_argument("--latent-dim", type=int, default=8, help="Latent dimension")
    parser.add_argument("--hidden-size", type=int, default=32, help="GRU hidden size")
    parser.add_argument("--num-layers", type=int, default=2, help="GRU layers")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--min-value", type=float, default=200.0, help="Drop rows where any PV value < this (default: 200)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--threshold-scale-warning", type=float, default=2.0,
                        help="Warning threshold = max_train_score * this scale (default: 2.0)")
    parser.add_argument("--threshold-scale-anomaly", type=float, default=3.5,
                        help="Anomaly threshold = max_train_score * this scale (default: 3.5)")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    data_dir = (args.data_dir or (base / "data" / "LLRF")).resolve()
    out_dir = (args.out_dir or (data_dir / "results")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stride = args.stride if args.stride is not None else max(1, args.seq_len // 2)

    print("Loading LLRF PV data...")
    X, t_sec, pv_names = build_aligned_matrix(data_dir, step_sec=args.step_sec, min_value=args.min_value)
    n_steps, n_pvs = X.shape

    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    # Enforce a physical noise floor to prevent hypersensitivity to seasonal drift
    std = np.maximum(std, 0.5)
    X_norm = ((X - mean) / std).astype(np.float32)

    print(f"Building sequences (seq_len={args.seq_len}, stride={stride})...")
    seqs, t_center = build_sequences(X_norm, t_sec, args.seq_len, stride=stride)
    print(f"  {seqs.shape[0]} sequences of shape ({args.seq_len}, {n_pvs})")

    device = torch.device(args.device if torch.cuda.is_available() or "cpu" in args.device else "cpu")
    print(f"Training one-class GRU on {device}...")
    model, history = train_model(
        seqs, latent_dim=args.latent_dim, hidden_size=args.hidden_size,
        num_layers=args.num_layers, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, device=str(device),
    )

    # ── Compute calibrated score thresholds from training data ──────────
    # This gives us a principled baseline: any score above p95 is unusual,
    # above p99 is very likely anomalous.
    from models.oneclass_gru import encode_all
    Z_train = encode_all(model, seqs, device)
    center_np = model.center.detach().cpu().numpy()
    train_scores = np.linalg.norm(Z_train - center_np, axis=1)

    score_stats = {
        "mean": float(train_scores.mean()),
        "std": float(train_scores.std()),
        "p50": float(np.percentile(train_scores, 50)),
        "p90": float(np.percentile(train_scores, 90)),
        "p95": float(np.percentile(train_scores, 95)),
        "p99": float(np.percentile(train_scores, 99)),
        "p99_5": float(np.percentile(train_scores, 99.5)),
        "p99_9": float(np.percentile(train_scores, 99.9)),
        "max": float(train_scores.max()),
    }
    # Thresholds: max_training_score * scale_factor.
    # Anchoring to the training max gives explicit, tunable headroom above the
    # worst clean sample — critical when training on ultra-clean data (e.g.
    # golden week) where sigma is tiny and any operational jitter exceeds mean+kσ.
    threshold_warning = score_stats["max"] * args.threshold_scale_warning
    threshold_anomaly = score_stats["max"] * args.threshold_scale_anomaly

    print(f"\n  Training score distribution:")
    print(f"    mean={score_stats['mean']:.4f}  std={score_stats['std']:.4f}")
    print(f"    p50={score_stats['p50']:.4f}  p90={score_stats['p90']:.4f}")
    print(f"    p95={score_stats['p95']:.4f}  p99={score_stats['p99']:.4f}")
    print(f"    p99.5={score_stats['p99_5']:.4f}  p99.9={score_stats['p99_9']:.4f}  max={score_stats['max']:.4f}")
    print(f"    → threshold_warning={threshold_warning:.4f}  ({args.threshold_scale_warning}x max)  "
          f"threshold_anomaly={threshold_anomaly:.4f}  ({args.threshold_scale_anomaly}x max)")

    # Save model
    torch.save({
        "model_state": model.state_dict(),
        "input_dim": n_pvs,
        "seq_len": args.seq_len,
        "step_sec": args.step_sec,
        "latent_dim": args.latent_dim,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "pv_names": pv_names,
        "norm_mean": mean,
        "norm_std": std,
        "score_stats": score_stats,
        "threshold_warning": threshold_warning,
        "threshold_anomaly": threshold_anomaly,
    }, out_dir / args.out_name)

    # Training curve
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(history["loss"], color="C0")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("One-class loss")
    ax.set_title("LLRF one-class GRU training")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "llrf_training_loss.png", dpi=150)
    plt.close()
    print(f"  Saved llrf_training_loss.png")

    print("Generating visualizations...")
    plot_all(model, seqs, t_center, X, t_sec, pv_names, out_dir, device)

    print(f"\nDone. All outputs saved to {out_dir}")


if __name__ == "__main__":
    main()

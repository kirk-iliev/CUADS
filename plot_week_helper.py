#!/usr/bin/env python3
"""
Week-long visualization helper for analyze_day.py.

Generates a 7-day stacked plot showing raw PV signals and anomaly scores.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from datetime import datetime, timezone, timedelta


def plot_week_results(
    week_data: list[dict],
    center_date_str: str,
    threshold_warning: float = 0.5,
    threshold_anomaly: float = 1.0,
    out_path=None,
):
    """
    Plot a week of anomaly data.

    Parameters
    ----------
    week_data : list[dict]
        List of 7 dicts, each with keys:
        - date_str: e.g. "2026-02-03"
        - scores: np.array of anomaly scores
        - t_center: np.array of timestamps (epoch seconds)
        - X_raw: np.array of raw PV values (n_steps, n_pvs)
        - t_raw: np.array of raw timestamps (epoch seconds)
        - pv_names: list of PV names
    center_date_str : str
        The central date (e.g. "2026-02-05")
    threshold_warning : float
        Warning threshold
    threshold_anomaly : float
        Anomaly threshold
    out_path : Path or None
        Save to file if provided, else display interactively
    """

    fig = plt.figure(figsize=(16, 14), facecolor="#0f1117")
    n_days = len(week_data)

    # Create subplots: 2 rows per day (PV signals + anomaly score)
    gs = GridSpec(
        n_days * 2, 1,
        figure=fig,
        hspace=0.25,
        top=0.95,
        bottom=0.05,
        left=0.08,
        right=0.97,
    )

    colors_pv = ["#42a5f5", "#ff7043", "#66bb6a", "#ffa726"]

    for day_idx, day_info in enumerate(week_data):
        if day_info.get("status") != "OK":
            continue

        date_str = day_info["date_str"]
        is_center = date_str == center_date_str
        title_color = "#4fc3f7" if is_center else "#aaa"

        # PV signals subplot
        ax_pv = fig.add_subplot(gs[day_idx * 2])
        X_raw = day_info["X_raw"]
        t_raw = day_info["t_raw"]
        pv_names = day_info["pv_names"]
        dt_raw = [datetime.fromtimestamp(t, tz=timezone.utc) for t in t_raw]

        for col, pv_name in enumerate(pv_names):
            label = pv_name.split(":")[-1]
            ax_pv.plot(
                dt_raw,
                X_raw[:, col],
                lw=0.8,
                color=colors_pv[col % len(colors_pv)],
                label=label,
                alpha=0.9,
            )

        ax_pv.set_ylabel("PV Value (V)", color="#aaa", fontsize=9)
        ax_pv.set_title(
            f"{date_str} ({datetime.strptime(date_str, '%Y-%m-%d').strftime('%A')}) "
            f"— Raw Signals",
            color=title_color,
            fontsize=10,
            fontweight="bold" if is_center else "normal",
        )
        ax_pv.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax_pv.set_facecolor("#1a1d2e")
        ax_pv.tick_params(colors="#888", which="both", labelsize=8)
        ax_pv.spines[:].set_color("#2a2d3e")
        ax_pv.grid(alpha=0.2)
        ax_pv.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.setp(ax_pv.xaxis.get_majorticklabels(), rotation=30, ha="right")

        # Anomaly score subplot
        ax_sc = fig.add_subplot(gs[day_idx * 2 + 1])
        scores = day_info["scores"]
        t_center = day_info["t_center"]
        dt_scores = [datetime.fromtimestamp(t, tz=timezone.utc) for t in t_center]

        # Plot thresholds
        valid_scores = scores[np.isfinite(scores)]
        if len(valid_scores) > 0:
            y_top = max(valid_scores.max() * 1.4, valid_scores.max() + 0.01)
        else:
            y_top = 0.2
        ax_sc.set_ylim(0, y_top)

        for threshold, color, label in [
            (threshold_warning, "#ffa726", f"Warn {threshold_warning:.4f}"),
            (threshold_anomaly, "#ef5350", f"Anom {threshold_anomaly:.4f}"),
        ]:
            if threshold <= y_top:
                ax_sc.axhspan(threshold, y_top, alpha=0.06, color=color, zorder=0)
                ax_sc.axhline(threshold, color=color, lw=0.8, ls="--", alpha=0.7)

        # Color points by severity
        valid = np.isfinite(scores)
        sc_vals = scores[valid]
        sc_times = [dt_scores[i] for i in range(len(scores)) if valid[i]]
        point_colors = [
            "#ef5350"
            if s > threshold_anomaly
            else "#ffa726"
            if s > threshold_warning
            else "#4fc3f7"
            for s in sc_vals
        ]
        ax_sc.scatter(sc_times, sc_vals, c=point_colors, s=3, zorder=3, linewidths=0)
        ax_sc.plot(sc_times, sc_vals, color="#4fc3f7", lw=0.6, alpha=0.5, zorder=2)

        ax_sc.set_ylabel("Score", color="#aaa", fontsize=9)
        ax_sc.set_title(
            f"{date_str} — Anomaly Score (mean={valid_scores.mean():.4f}, "
            f"max={valid_scores.max():.4f})",
            color=title_color,
            fontsize=10,
            fontweight="bold" if is_center else "normal",
        )
        ax_sc.set_facecolor("#1a1d2e")
        ax_sc.tick_params(colors="#888", which="both", labelsize=8)
        ax_sc.spines[:].set_color("#2a2d3e")
        ax_sc.grid(alpha=0.2)
        ax_sc.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.setp(ax_sc.xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle(
        f"LLRF Anomaly Detection — Week View ({center_date_str} in center)",
        color="#4fc3f7",
        fontsize=13,
        fontweight="bold",
    )

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Figure saved → {out_path}")
    else:
        plt.show()

    plt.close()

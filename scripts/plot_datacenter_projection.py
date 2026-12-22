"""Generate Fig. 12 (2-column): Model-Calibrated Datacenter B200 Fleet, Cost & Energy Bar-Chart Comparison."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.25), dpi=300)
    c_p1 = "#B83A3A"   # Monolithic cloud baseline (reported / current trajectory)
    c_p7 = "#1F6F78"   # Embedding streaming (projected P7)
    w = 0.34
    gap = 0.04

    # ------------------------------------------------------------------
    # Panel (a): Provisioned B200 GPUs across DAU scales (log scale)
    # ------------------------------------------------------------------
    ax = axes[0]
    scales = ["100k DAU\n(182B tok)", "1M DAU\n(1.83T tok)", "10M DAU\n(18.3T tok)"]
    x = np.arange(len(scales))
    gpus_p1 = np.array([4, 34, 331], dtype=float)
    gpus_p7 = np.array([1, 4, 35], dtype=float)
    pct_gpu = ["-75.0%", "-88.2%", "-89.4%"]

    b1 = ax.bar(x - (w + gap) / 2, gpus_p1, width=w, color=c_p1, edgecolor="#222222", linewidth=0.5, label="Monolith Baseline (P1)")
    b2 = ax.bar(x + (w + gap) / 2, gpus_p7, width=w, color=c_p7, edgecolor="#222222", linewidth=0.5, label="Embedding Streaming (P7)")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1300)
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylabel("Provisioned B200 GPUs (log)")
    ax.set_title("(a) Datacenter GPU Fleet Size")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    for i in range(len(scales)):
        ax.text(x[i] - (w + gap) / 2, gpus_p1[i] * 1.16, f"{int(gpus_p1[i])}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#7A1C1C")
        ax.text(x[i] + (w + gap) / 2 + 0.03, gpus_p7[i] * 1.16, f"{int(gpus_p7[i])}\n{pct_gpu[i]}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#124E55")

    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # ------------------------------------------------------------------
    # Panel (b): Annual B200 Fleet Cost at 10M DAU across Reported vs Stress Tiers
    # ------------------------------------------------------------------
    ax = axes[1]
    tiers = ["2025 Reported\n($4.40/hr)", "2026 Reported\n($8.08/hr)", "Stress Tier\n($12.00/hr)"]
    rates = np.array([4.40, 8.08, 12.00])
    hours_yr = 8760.0
    cost_p1 = 331 * hours_yr * rates / 1e6   # [12.76, 23.43, 34.80] $M/yr
    cost_p7 = 35 * hours_yr * rates / 1e6    # [ 1.35,  2.48,  3.68] $M/yr
    savings = cost_p1 - cost_p7              # [11.41, 20.95, 31.12] $M/yr

    ax.bar(x - (w + gap) / 2, cost_p1, width=w, color=c_p1, edgecolor="#222222", linewidth=0.5, label="Monolith Baseline (P1)")
    ax.bar(x + (w + gap) / 2, cost_p7, width=w, color=c_p7, edgecolor="#222222", linewidth=0.5, label="Embedding Streaming (P7)")
    ax.set_ylim(0, 43.0)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylabel("Annual B200 Cost at 10M DAU ($M/yr)")
    ax.set_title("(b) Reported Rates vs. Projected Cost (10M DAU)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    callout_y = [18.0, 17.5, 19.5]
    for i in range(len(tiers)):
        ax.text(x[i] - (w + gap) / 2, cost_p1[i] + 0.7, f"${cost_p1[i]:.2f}M", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#7A1C1C")
        ax.text(x[i] + (w + gap) / 2, cost_p7[i] + 0.7, f"${cost_p7[i]:.2f}M", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#124E55")
        ax.annotate(
            f"-${savings[i]:.2f}M",
            xy=(x[i] + (w + gap) / 2, cost_p7[i] + 3.6),
            xytext=(x[i] + (w + gap) / 2 + 0.05, callout_y[i]),
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F5132",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#E9F7EF", edgecolor="#2E8B57", linewidth=0.6),
            arrowprops=dict(arrowstyle="->", color="#2E8B57", lw=0.75),
        )

    # ------------------------------------------------------------------
    # Panel (c): Annual Server Electricity (MWh/yr, PUE=1.25, log scale)
    # ------------------------------------------------------------------
    ax = axes[2]
    mwh_p1 = np.array([6.5, 65.3, 653.0])
    mwh_p7 = np.array([0.07, 0.70, 7.0])

    ax.bar(x - (w + gap) / 2, mwh_p1, width=w, color=c_p1, edgecolor="#222222", linewidth=0.5, label="Monolith Baseline (P1)")
    ax.bar(x + (w + gap) / 2, mwh_p7, width=w, color=c_p7, edgecolor="#222222", linewidth=0.5, label="Embedding Streaming (P7)")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 2800)
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylabel("Server Electricity (MWh/yr, PUE 1.25, log)")
    ax.set_title("(c) Annual Server Electricity (-98.9%)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    for i in range(len(scales)):
        ax.text(x[i] - (w + gap) / 2, mwh_p1[i] * 1.18, f"{mwh_p1[i]:g}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#7A1C1C")
        ax.text(x[i] + (w + gap) / 2, mwh_p7[i] * 1.18, f"{mwh_p7[i]:g}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#124E55")

    fig.tight_layout(w_pad=1.6)
    out = Path("paper/figures/fig_v3_4_datacenter_projection.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

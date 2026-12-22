"""
Upgrade Figure 13 (paper/figures/fig8_long_context_vram.pdf) directly from
verified Cycle 32 & Cycle 33 real RTX 5070 BF16 measurements spanning
N = 256 -> 32,768 tokens (93.6x speedup, 11.2x less VRAM at the 8.52 GB cliff).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(__import__("tempfile").gettempdir(), "codecpilot_mpl"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    c32 = json.loads((ROOT / "results" / "cycle32" / "cycle32_summary.json").read_text(encoding="utf-8"))
    c33 = json.loads((ROOT / "results" / "cycle33" / "cycle33_summary.json").read_text(encoding="utf-8"))

    # Merge exact N = 256..8192 (Cycle 32) and 16384..32768 (Cycle 33), all B=16, K=16, BF16
    by_n = {}
    for row in c32["exp32_1_8k_vram_wall"]["sweep"]:
        by_n[row["N_tokens"]] = row
    for row in c33["exp33_1_16k_32k_oom_wall"]["sweep"]:
        by_n[row["N_tokens"]] = row

    ns = sorted(by_n.keys())
    std_ms = [by_n[n]["std_full_token"]["ms"] for n in ns]
    fego_ms = [by_n[n]["fego_k16"]["ms"] for n in ns]
    fastbi_ms = [by_n[n]["fastbi_k16"]["ms"] for n in ns]

    std_vram = [by_n[n]["std_full_token"]["vram_mb"] for n in ns]
    fego_vram = [by_n[n]["fego_k16"]["vram_mb"] for n in ns]
    fastbi_vram = [by_n[n]["fastbi_k16"]["vram_mb"] for n in ns]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=300)
    x = np.arange(len(ns))
    xlabels = [str(n) if n < 1024 else f"{n // 1024}k" for n in ns]

    # Panel (a): Forward latency (log scale to cleanly show 6.7 ms -> 13,815 ms)
    ax1.plot(x, std_ms, "-o", color="#d62728", lw=2.2, ms=5.5, label=r"Full-Token Std Transformer ($O(N^2)$)")
    ax1.plot(x, fastbi_ms, "-s", color="#2ca02c", lw=2.2, ms=5.5, label=r"Fast-BiFEGO ($I(U;U')=0$, $L=N/16$)")
    ax1.plot(x, fego_ms, "-^", color="#1f77b4", lw=2.2, ms=5.5, label=r"FEGO-JEPA ($O((N/16)^2)$)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_xlabel("Context Window Length $N$ (Tokens, $B=16$, BF16)")
    ax1.set_ylabel("Server Forward Latency (ms, log) $\\downarrow$")
    ax1.set_title("(a) Breaking Quadratic Attention to $N=32{,}768$")
    ax1.grid(True, which="both", ls="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.set_ylim(2.5, 32000)

    # Callout annotations at 32k (placed cleanly in open whitespace)
    ax1.annotate(
        "93.6$\\times$ faster\n(147.6 vs 13,815 ms)",
        xy=(x[-1], fego_ms[-1]),
        xytext=(x[-1] - 2.45, 5.5),
        fontsize=8.2,
        fontweight="bold",
        color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1f77b4", alpha=0.95),
    )
    ax1.annotate(
        "32.5$\\times$ faster\n(425.1 ms)",
        xy=(x[-1], fastbi_ms[-1]),
        xytext=(x[-1] - 4.35, 1450.0),
        fontsize=8.0,
        fontweight="bold",
        color="#2ca02c",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c", alpha=0.95),
    )

    # Panel (b): Peak Server GPU VRAM & RTX 5070 8.52 GB Ceiling
    ax2.plot(x, std_vram, "-o", color="#d62728", lw=2.2, ms=5.5, label="Full-Token Std Transformer")
    ax2.plot(x, fastbi_vram, "-s", color="#2ca02c", lw=2.2, ms=5.5, label=r"Fast-BiFEGO ($3.51\times$ Less VRAM)")
    ax2.plot(x, fego_vram, "-^", color="#1f77b4", lw=2.2, ms=5.5, label=r"FEGO-JEPA ($11.2\times$ Less VRAM)")
    ax2.fill_between(x, fego_vram, std_vram, color="#1f77b4", alpha=0.10, label="Saved HBM / KV-Cache Capacity")
    ax2.axhline(8520, color="#7f0000", ls="--", lw=1.3, label="RTX 5070 8.52 GB Hardware Cliff")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("Context Window Length $N$ (Tokens, $B=16$, BF16)")
    ax2.set_ylabel("Peak Server GPU VRAM (MB) $\\downarrow$")
    ax2.set_title("(b) Breaking the HBM / KV-Cache Memory Cliff")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.set_ylim(0, 9600)

    ax2.text(x[-1] - 0.12, std_vram[-1] - 720, "8,334 MB\n(97.8% OOM)", color="#d62728", fontsize=8.0, fontweight="bold", ha="right")
    ax2.annotate(
        "2,375 MB (3.51$\\times$)",
        xy=(x[-1], fastbi_vram[-1]),
        xytext=(x[-1] - 3.15, 2950),
        fontsize=8.1,
        fontweight="bold",
        color="#2ca02c",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2ca02c", alpha=0.95),
    )
    ax2.annotate(
        "745 MB (11.2$\\times$)",
        xy=(x[-1], fego_vram[-1]),
        xytext=(x[-1] - 2.45, 1280),
        fontsize=8.1,
        fontweight="bold",
        color="#1f77b4",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1f77b4", alpha=0.95),
    )

    fig.tight_layout(w_pad=2.2)
    out_pdf = ROOT / "paper" / "figures" / "fig5_long_context_vram_wall.pdf"
    out_png = ROOT / "paper" / "figures" / "fig5_long_context_vram_wall.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[Plot] Upgraded Figure 13 -> {out_pdf}")


if __name__ == "__main__":
    main()

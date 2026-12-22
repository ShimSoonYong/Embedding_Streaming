"""
Generate Publication-Grade Vector Figures for CODECpilot v3 (Open-Weight Frontier
Frontier, 7-Paradigm x 12-Benchmark MANOVA, and DDR-vs-HBM Arbitrage Manuscript):
  - paper/figures/fig_v3_1_7paradigm_manova_cva.pdf
  - paper/figures/fig_v3_2_ddr_hbm_arbitrage_and_training.pdf
  - paper/figures/fig_v3_3_multimodal_7paradigm.pdf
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
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = ROOT / "results" / "v3_frontier"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


P_ORDER = [
    "P1_Cloud_Monolith_HBM",
    "P2_Server_KV_Comp_CacheGen",
    "P3_Cloud_GPU_TEE",
    "P4_Plain_Split_EmbHead",
    "P5_Permutation_Split",
    "P6_Speculative_EdgeCloud_SLED",
    "P7_CODECpilot_DDR_Split",
]
P_SHORT = {
    "P1_Cloud_Monolith_HBM": "P1\nMonolith",
    "P2_Server_KV_Comp_CacheGen": "P2\nCacheGen",
    "P3_Cloud_GPU_TEE": "P3\nGPU TEE",
    "P4_Plain_Split_EmbHead": "P4\nPlainSplit",
    "P5_Permutation_Split": "P5\nPermSplit",
    "P6_Speculative_EdgeCloud_SLED": "P6\nSLED",
    "P7_CODECpilot_DDR_Split": "P7\nCODECpilot",
}
P_COLORS = {
    "P1_Cloud_Monolith_HBM": "#d62728",
    "P2_Server_KV_Comp_CacheGen": "#e377c2",
    "P3_Cloud_GPU_TEE": "#8c564b",
    "P4_Plain_Split_EmbHead": "#ff7f0e",
    "P5_Permutation_Split": "#9467bd",
    "P6_Speculative_EdgeCloud_SLED": "#17becf",
    "P7_CODECpilot_DDR_Split": "#2ca02c",
}


def draw_cov_ellipse(ax, pts: np.ndarray, color: str, n_std: float = 1.96) -> None:
    if len(pts) < 3:
        return
    mean = pts.mean(axis=0)
    cov = np.cov(pts.T) + np.eye(2) * 1e-4
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.clip(vals[order], 1e-6, None), vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(vals)
    ax.add_patch(Ellipse(xy=mean, width=w, height=h, angle=theta, edgecolor=color, facecolor=color, alpha=0.14, lw=1.3))


def plot_v3_fig1() -> None:
    d1 = json.loads((V3_DIR / "design1_7paradigm_frontier_manova.json").read_text(encoding="utf-8"))
    m = d1["manova_analysis"]
    means = m["treatment_means"]
    tstat = m["manova_by_term"]["Paradigm"]
    perm = m["diagnostics"]["permanova_blocked"]
    df = pd.DataFrame(d1["records"])

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9.4, "axes.labelsize": 8.5, "legend.fontsize": 7.0})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.0), dpi=300)

    # Panel (a): 7-Paradigm Multi-Objective Comparison
    x = np.arange(len(P_ORDER))
    w = 0.26
    util = [means[p]["Utility_Pct"]["mean"] for p in P_ORDER]
    util_sd = [means[p]["Utility_Pct"]["std"] for p in P_ORDER]
    sec = [means[p]["ZeroKey_Secrecy_Pct"]["mean"] for p in P_ORDER]
    hbm_e = [max(0.0, min(100.0, (means[p]["HBM_Energy_Savings_Log10"]["mean"] + 0.15) / 1.65 * 100.0)) for p in P_ORDER]

    ax1.bar(x - w, util, w, yerr=util_sd, capsize=1.8, color="#1f77b4", label="Utility Retention (%)")
    ax1.bar(x, sec, w, color="#2ca02c", label="Zero-Key Secrecy (%)")
    ax1.bar(x + w, hbm_e, w, color="#ff7f0e", label="HBM+Energy Index")
    ax1.set_xticks(x)
    ax1.set_xticklabels([P_SHORT[p] for p in P_ORDER], fontsize=7.0)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Score (0-100, Higher is Better)")
    ax1.set_title("(a) 7-Paradigm x 7-Open-Weight-LLM x 8-Bench (N=168)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax1.text(
        0.98, 0.96,
        f"Pillai V={tstat['pillai_trace']['stat']:.2f}\n"
        f"p={tstat['pillai_trace']['p_value']:.1e}\n"
        f"PERMANOVA p={perm['p_perm']:.4f}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2ca02c", alpha=0.94),
    )

    # Panel (b): CVA 2D Discriminant Biplot
    pts = m["canonical_variate_analysis"]["points"]
    ratios = m["canonical_variate_analysis"]["explained_canonical_ratio"]
    for p in P_ORDER:
        arr = np.array([[pt["cv1"], pt["cv2"]] for pt in pts if pt["treatment"] == p])
        if len(arr) == 0:
            continue
        col = P_COLORS[p]
        ax2.scatter(arr[:, 0], arr[:, 1], s=20, color=col, alpha=0.65, edgecolors="white", lw=0.3, label=P_SHORT[p].replace("\n", ": "))
        draw_cov_ellipse(ax2, arr, col, n_std=1.96)
        c = arr.mean(axis=0)
        ax2.scatter([c[0]], [c[1]], s=70, marker="X", color=col, edgecolors="black", lw=0.7, zorder=5)
    ax2.set_xlabel(f"Canonical Variate 1 ({ratios[0]*100:.1f}% Discriminant Var.)")
    ax2.set_ylabel(f"Canonical Variate 2 ({ratios[1]*100:.1f}% Discriminant Var.)")
    ax2.set_title("(b) 7-Paradigm MANOVA CVA Biplot (95% CI)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="best", frameon=True, framealpha=0.90, fontsize=6.5, ncol=2)

    # Panel (c): Per-Frontier-Model Server HBM Footprint (N=8k, B=16): Monolith vs CODECpilot DDR-Split
    tels = next(v for k, v in d1.items() if k.endswith("llm_telemetries"))
    keys = list(tels.keys())
    mono_hbm = [tels[k]["monolith_hbm_8k_gb"] for k in keys]
    codec_hbm = [float(df[(df["RowFrontierLLM"] == k) & (df["Paradigm"] == "P7_CODECpilot_DDR_Split")]["Server_HBM_8k_GB"].mean()) for k in keys]
    short_m = [
        k.replace("Google_", "").replace("MS_", "").replace("Meta_", "").replace("OpenAI_", "").replace("_", "\n")
        for k in keys
    ]
    xm = np.arange(len(keys))
    ax3.bar(xm - 0.18, mono_hbm, 0.36, color="#d62728", label="P1: Cloud Monolith HBM")
    ax3.bar(xm + 0.18, codec_hbm, 0.36, color="#2ca02c", label="P7: CODECpilot Server HBM")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(short_m, fontsize=6.8)
    ax3.set_ylim(0, 30.5)
    ax3.set_ylabel("Server VRAM Footprint @ 8k, B=16 (GB) $\\downarrow$")
    ax3.set_title("(c) Server VRAM Saved Across 7 Open-Weight LLMs")
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)
    for i, (mh, ch) in enumerate(zip(mono_hbm, codec_hbm)):
        ax3.text(
            i + 0.22, ch + 0.65, f"{mh/max(ch,0.1):.1f}x",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1b7837",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
        )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig_v3_1_7paradigm_manova_cva.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_v3_1_7paradigm_manova_cva.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[Plot] Saved {FIG_DIR / 'fig_v3_1_7paradigm_manova_cva.pdf'}")


def plot_v3_fig2() -> None:
    d2 = json.loads((V3_DIR / "design2_ddr_hbm_arbitrage_manova.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(d2["records"])
    sn = d2["split_native_pretraining_ablation"]

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9.4, "axes.labelsize": 8.5, "legend.fontsize": 7.0})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 3.9), dpi=300)

    # Panel (a): Aggressive Client DDR Offload Tiers vs Server HBM Reduction (2k, 8k, 32k)
    tiers = ["Tier1_0.5GB_Vocab", "Tier2_1.5GB_VocabSplitKV", "Tier3_3.0GB_HeavyDDR_32kKV"]
    tlabels = ["Tier 1\n(~1.0GB RAM:\nVocab)", "Tier 2\n(~3.6GB RAM:\nVocab+KV)", "Tier 3\n(~4.7GB RAM:\nHeavyDec+32k)"]
    ctxs = ["Ctx_2048", "Ctx_8192", "Ctx_32768"]
    c_cols = ["#6baed6", "#2171b5", "#08306b"]
    x = np.arange(len(tiers))
    w = 0.25
    for idx_c, (ctx, col) in enumerate(zip(ctxs, c_cols)):
        vals = [float(df[(df["DDR_Tier"] == t) & (df["ContextLen"] == ctx)]["HBM_Saving_x"].mean()) for t in tiers]
        ax1.bar(x + (idx_c - 1) * w, vals, w, color=col, label=ctx.replace("Ctx_", "N="))
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels, fontsize=7.3)
    ax1.set_ylabel("Server HBM Reduction Ratio ($\\times$) $\\uparrow$")
    ax1.set_title("(a) Consumer-Funded Edge RAM vs. Server HBM CapEx")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Real Client CPU/iNPU + RTX 5070 Aggregate Server tok/s & CapEx-to-Revenue Inversion
    user_toks = [float(df[df["DDR_Tier"] == t]["Eff_User_Tok_s"].mean()) for t in tiers]
    capex_cut = [float(df[df["DDR_Tier"] == t]["CapEx_Reduction_Pct"].mean()) for t in tiers]
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x - 0.17, user_toks, 0.34, color="#2ca02c", label="Per-User E2E tok/s (Client+GPU)")
    b2 = ax2_r.bar(x + 0.17, capex_cut, 0.34, color="#ff7f0e", label="Corporate Server CapEx Cut (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Tier 1\n(Vocab)", "Tier 2\n(+Split+KV)", "Tier 3\n(+HeavyDec)"], fontsize=8.0)
    ax2.set_ylabel("Measured E2E Per-User tok/s $\\uparrow$", color="#2ca02c")
    ax2_r.set_ylabel("Corporate CapEx Eliminated (%) $\\uparrow$", color="#d95f02")
    ax2_r.set_ylim(0, 108)
    ax2.set_title("(b) CapEx Cost -> Consumer Revenue Inversion")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    lines = [b1, b2]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (c): Controlled 3-Seed Split-Native Pre-Training vs Drop-In Extraction vs Post-Hoc Split
    modes = ["A_PostHoc_Naive_Split", "B_DropIn_Asym_Extraction", "C_SplitNative_PreTrain_Obj"]
    mlabels = ["A. Naive\nPost-Hoc Split", "B. Drop-In\nExtraction", "C. Split-Native\nPre-Training"]
    int4_m = [sn[m]["int4_top5_mean"] for m in modes]
    int4_s = [sn[m]["int4_top5_std"] for m in modes]
    int2_m = [sn[m]["int2_top5_mean"] for m in modes]
    int2_s = [sn[m]["int2_top5_std"] for m in modes]
    xm = np.arange(len(modes))
    ax3.bar(xm - 0.18, int4_m, 0.36, yerr=int4_s, capsize=2.5, color="#1f77b4", label="Encrypted INT4 Top-5 (%)")
    ax3.bar(xm + 0.18, int2_m, 0.36, yerr=int2_s, capsize=2.5, color="#2ca02c", label="Encrypted INT2 Top-5 (%)")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(mlabels, fontsize=7.8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Unseen-Key Top-5 Retention (%) $\\uparrow$")
    ax3.set_title("(c) 3.84B Phi-4-mini: Training Paradigm (3s)")
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    for i in range(3):
        ax3.text(
            i + 0.18, min(109.0, int2_m[i] + int2_s[i] + 3.2), f"{int2_m[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b7837",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
        )

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig_v3_2_ddr_hbm_arbitrage_and_training.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_v3_2_ddr_hbm_arbitrage_and_training.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[Plot] Saved {FIG_DIR / 'fig_v3_2_ddr_hbm_arbitrage_and_training.pdf'}")


def plot_v3_fig3() -> None:
    d3 = json.loads((V3_DIR / "design3_7paradigm_multimodal_manova.json").read_text(encoding="utf-8"))
    m = d3["manova_analysis"]
    means = m["treatment_means"]
    tstat = m["manova_by_term"]["Paradigm"]
    perm = m["diagnostics"]["permanova_blocked"]

    plt.rcParams.update({"font.family": "serif", "font.size": 8.6, "axes.titlesize": 9.6, "axes.labelsize": 8.6, "legend.fontsize": 7.2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.8), dpi=300)

    x = np.arange(len(P_ORDER))
    w = 0.26
    util = [means[p]["Utility_Pct"]["mean"] for p in P_ORDER]
    util_sd = [means[p]["Utility_Pct"]["std"] for p in P_ORDER]
    sec = [means[p]["ZeroKey_Secrecy_Pct"]["mean"] for p in P_ORDER]
    hbme = [max(0.0, min(100.0, (means[p]["HBM_Energy_Savings_Log10"]["mean"] + 0.1) / 1.35 * 100.0)) for p in P_ORDER]

    ax1.bar(x - w, util, w, yerr=util_sd, capsize=2, color="#1f77b4", label="Accuracy / Top-5 (%)")
    ax1.bar(x, sec, w, color="#2ca02c", label="Zero-Key Secrecy (%)")
    ax1.bar(x + w, hbme, w, color="#ff7f0e", label="HBM+Energy Index")
    ax1.set_xticks(x)
    ax1.set_xticklabels([P_SHORT[p] for p in P_ORDER], fontsize=7.4)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Score (0-100, Higher is Better)")
    ax1.set_title("(a) 7-Paradigm x 4-Encoder x 4-Multimodal (N=112)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    ax1.text(
        0.98, 0.96,
        f"Pillai V={tstat['pillai_trace']['stat']:.2f}\n"
        f"p={tstat['pillai_trace']['p_value']:.1e}\n"
        f"PERMANOVA p={perm['p_perm']:.4f}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1f77b4", alpha=0.94),
    )

    # Panel (b): CVA Biplot for Multimodal 7-Paradigm MANOVA
    pts = m["canonical_variate_analysis"]["points"]
    ratios = m["canonical_variate_analysis"]["explained_canonical_ratio"]
    for p in P_ORDER:
        arr = np.array([[pt["cv1"], pt["cv2"]] for pt in pts if pt["treatment"] == p])
        if len(arr) == 0:
            continue
        col = P_COLORS[p]
        ax2.scatter(arr[:, 0], arr[:, 1], s=22, color=col, alpha=0.68, edgecolors="white", lw=0.3, label=P_SHORT[p].replace("\n", ": "))
        draw_cov_ellipse(ax2, arr, col, n_std=1.96)
        c = arr.mean(axis=0)
        ax2.scatter([c[0]], [c[1]], s=75, marker="X", color=col, edgecolors="black", lw=0.7, zorder=5)
    ax2.set_xlabel(f"Canonical Variate 1 ({ratios[0]*100:.1f}% Discriminant Var.)")
    ax2.set_ylabel(f"Canonical Variate 2 ({ratios[1]*100:.1f}% Discriminant Var.)")
    ax2.set_title("(b) Multimodal 7-Paradigm CVA Biplot (95% CI)")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v/1000))}k" if abs(v) >= 1000 else f"{int(round(v))}"))
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6, ncol=2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig_v3_3_multimodal_7paradigm.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_v3_3_multimodal_7paradigm.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[Plot] Saved {FIG_DIR / 'fig_v3_3_multimodal_7paradigm.pdf'}")


if __name__ == "__main__":
    plot_v3_fig1()
    plot_v3_fig2()
    plot_v3_fig3()

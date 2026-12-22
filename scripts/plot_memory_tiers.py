"""
Generate dry, neutral, non-exaggerated archival engineering figures for Design V
(Six-Tier System-Memory-Scaled CODECpilot Family: 8 GB – 64 GB).

Design standards:
  - Honest full/zero-anchored y-axes (no truncated baselines exaggerating small deltas)
  - Explicit 95% bootstrap confidence intervals / error bars on every plotted mean
  - Muted archival color palette (slate blue, teal, warm charcoal, muted rust)
  - Explicit visual reporting of diminishing marginal returns at 48–64 GB
  - Distinct marker fill if any tier exceeded physical RAM headroom (swap > 512 MB)

Outputs:
  1. paper/figures/fig_v4_1_memory_tier_scaling.pdf  (3-panel engineering scaling plot)
  2. paper/figures/fig_v4_2_tier_economics_pareto.pdf (2-panel marginal relief & Pareto plot)
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "results" / "v4_memory_tiers" / "design5_6tier_memory_scaling_manova.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ORDERED_TIERS = ("M1_8G", "M2_16G", "M3_24G", "M4_32G", "M5_48G", "M6_64G")


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.4,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
    })


def build_fig_v4_1(obj: dict) -> None:
    _setup_style()
    ts = obj["tier_summaries"]
    trends = obj["trend_and_diminishing_returns"]

    rams = np.array([ts[t]["host_ram_gb"] for t in ORDERED_TIERS], dtype=float)
    x_pos = np.arange(len(ORDERED_TIERS))
    x_labels = [f"{int(r)} GB\n({ts[t]['active_client_params_b']:.1f}B)" for r, t in zip(rams, ORDERED_TIERS)]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.45), dpi=300)

    c_int4 = "#2B5B84"   # slate blue
    c_int2 = "#4F8A8B"   # muted teal
    c_mmlu = "#6B4C7A"   # muted plum
    c_vram = "#2E6F40"   # archival forest
    c_sec = "#666666"    # neutral gray
    c_tok = "#8C4A27"    # muted sienna

    # ------------------------------------------------------------------
    # Panel (a): Perceived Output Quality & Real MMLU/ARC vs System RAM (0–100% honest axis)
    # ------------------------------------------------------------------
    ax = axes[0]
    q4_m = np.array([ts[t]["perceived_quality_int4"]["mean"] for t in ORDERED_TIERS])
    q4_lo = np.array([ts[t]["perceived_quality_int4"]["ci95_lo"] for t in ORDERED_TIERS])
    q4_hi = np.array([ts[t]["perceived_quality_int4"]["ci95_hi"] for t in ORDERED_TIERS])

    q2_m = np.array([ts[t]["perceived_quality_int2"]["mean"] for t in ORDERED_TIERS])
    q2_lo = np.array([ts[t]["perceived_quality_int2"]["ci95_lo"] for t in ORDERED_TIERS])
    q2_hi = np.array([ts[t]["perceived_quality_int2"]["ci95_hi"] for t in ORDERED_TIERS])

    mmlu_4 = np.array([ts[t]["real_mmlu_int4_pct"] for t in ORDERED_TIERS])
    arc_4 = np.array([ts[t]["real_arc_int4_pct"] for t in ORDERED_TIERS])

    ax.errorbar(x_pos, q4_m, yerr=[q4_m - q4_lo, q4_hi - q4_m], fmt="-o", color=c_int4,
                linewidth=1.5, markersize=4.8, capsize=2.8, label="Composite Quality (INT4, 95% CI)")
    ax.errorbar(x_pos, q2_m, yerr=[q2_m - q2_lo, q2_hi - q2_m], fmt="--s", color=c_int2,
                linewidth=1.3, markersize=4.3, capsize=2.5, label="Composite Quality (INT2, 95% CI)")
    ax.plot(x_pos, mmlu_4, ":^", color=c_mmlu, linewidth=1.2, markersize=4.5, label="Real MMLU-400 Acc. (INT4)")
    ax.plot(x_pos, arc_4, "-.d", color="#9E6B43", linewidth=1.1, markersize=4.0, label="Real ARC-C-400 Acc. (INT4)")

    ax.set_ylim(0, 108)  # honest 0-100% axis — zero visual exaggeration!
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=7.0)
    ax.set_xlabel("Client System RAM Tier (Active Client Params)")
    ax.set_ylabel("Held-Out Accuracy / Quality (%)")
    ax.set_title("(a) User-Perceived Quality Scaling")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    jt_q = trends["Perceived_Quality_Pct"]["jonckheere_terpstra"]
    poly_q = trends["Perceived_Quality_Pct"]["orthogonal_polynomial_contrasts"]["log2_ram_quadratic"]
    ax.text(
        0.03, 0.96,
        f"JT Z={jt_q['Z_stat']:+.2f} (p={jt_q['p_two_sided']:.1e})\nQuad. t={poly_q['t_stat']:+.2f} (p={poly_q['p_value']:.2g})",
        transform=ax.transAxes, fontsize=6.7, va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F7F7F7", edgecolor="#CCCCCC", linewidth=0.6),
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.5)

    # ------------------------------------------------------------------
    # Panel (b): Server VRAM Reduction (8k & Native Context) + Invariant Zero-Key Secrecy
    # ------------------------------------------------------------------
    ax = axes[1]
    vram_nat = np.array([ts[t]["server_vram_saving_x_native"] for t in ORDERED_TIERS])
    vram_8k = np.array([ts[t]["server_vram_saving_x_fixed8k"] for t in ORDERED_TIERS])
    sec_m = np.array([ts[t]["secrecy_pct"]["mean"] for t in ORDERED_TIERS])
    sec_lo = np.array([ts[t]["secrecy_pct"]["ci95_lo"] for t in ORDERED_TIERS])
    sec_hi = np.array([ts[t]["secrecy_pct"]["ci95_hi"] for t in ORDERED_TIERS])

    w = 0.34
    ax.bar(x_pos - w / 2, vram_nat, width=w, color=c_vram, edgecolor="#222222", linewidth=0.5, label="VRAM Saving (Native 8k–128k)")
    ax.bar(x_pos + w / 2, vram_8k, width=w, color="#8AB89A", edgecolor="#222222", linewidth=0.5, label="VRAM Saving (Matched 8k)")
    for i in range(len(x_pos)):
        ax.text(x_pos[i] - w / 2, vram_nat[i] + 0.5, f"{vram_nat[i]:.1f}x", ha="center", va="bottom", fontsize=6.6, color="#1D4D2B")

    ax.set_ylim(0, max(vram_nat) * 1.48)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=7.0)
    ax.set_xlabel("Client System RAM Tier (Active Client Params)")
    ax.set_ylabel("Server VRAM Reduction Factor (x)")
    ax.set_title("(b) Server VRAM Relief & Secrecy")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.errorbar(x_pos, sec_m, yerr=[sec_m - sec_lo, sec_hi - sec_m], fmt="--o", color=c_sec,
                 linewidth=1.1, markersize=3.8, capsize=2.2, label="Zero-Key Secrecy (%)")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Zero-Key Secrecy (%)", color=c_sec)
    ax2.tick_params(axis="y", labelcolor=c_sec)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.78), frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.1)

    # ------------------------------------------------------------------
    # Panel (c): Live Measured Client RSS (GB), Effective User tok/s & Local KV Capacity
    # ------------------------------------------------------------------
    ax = axes[2]
    rss = np.array([ts[t]["live_client_rss_gb"] for t in ORDERED_TIERS])
    tok_m = np.array([ts[t]["eff_user_tok_s"]["mean"] for t in ORDERED_TIERS])
    tok_lo = np.array([ts[t]["eff_user_tok_s"]["ci95_lo"] for t in ORDERED_TIERS])
    tok_hi = np.array([ts[t]["eff_user_tok_s"]["ci95_hi"] for t in ORDERED_TIERS])
    res_flags = [ts[t]["resident_in_physical_ram"] for t in ORDERED_TIERS]

    ax.bar(x_pos, rss, width=0.52, color="#D1DBE5", edgecolor="#3B5B7A", linewidth=0.6, label="Measured Live Client RSS (GB)")
    for i in range(len(x_pos)):
        kv_k = ts[ORDERED_TIERS[i]]["local_kv_context_tokens"] // 1024
        ax.text(x_pos[i], rss[i] + 0.9, f"{rss[i]:.1f}G\n({kv_k}k)", ha="center", va="bottom", fontsize=6.4, color="#2B445E")
    ax.set_ylim(0, max(rss) * 1.32)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=7.0)
    ax.set_xlabel("Client System RAM Tier (Active Client Params)")
    ax.set_ylabel("Live Process RSS in 64 GB Host (GB)", color="#2B445E")
    ax.set_title("(c) Live Client RAM & End-to-End Throughput")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax3 = ax.twinx()
    ax3.spines["top"].set_visible(False)
    for i in range(len(x_pos)):
        mfc = c_tok if res_flags[i] else "white"
        ax3.errorbar(x_pos[i], tok_m[i], yerr=[[tok_m[i] - tok_lo[i]], [tok_hi[i] - tok_m[i]]],
                     fmt="o", color=c_tok, markerfacecolor=mfc, markersize=5.0, capsize=2.5)
    ax3.plot(x_pos, tok_m, "-", color=c_tok, linewidth=1.4, label="End-to-End User tok/s (95% CI)")
    ax3.set_ylim(0, max(tok_m) * 1.30)
    ax3.set_ylabel("Effective User Throughput (tok/s)", color=c_tok)
    ax3.tick_params(axis="y", labelcolor=c_tok)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.5)

    fig.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig_v4_1_memory_tier_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size} bytes)")


def build_fig_v4_2(obj: dict) -> None:
    _setup_style()
    ts = obj["tier_summaries"]
    msteps = obj["marginal_transitions"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), dpi=300)

    # ------------------------------------------------------------------
    # Panel (a): Marginal Gains per +8 GB Client RAM Step (Diminishing Returns Analysis)
    # ------------------------------------------------------------------
    ax = axes[0]
    labels = [m["transition"] for m in msteps]
    x = np.arange(len(labels))
    dq_8g = np.array([m["quality_pp_per_8gb"] for m in msteps])
    dsave_8g = np.array([m["b200_saving_m_per_8gb"] for m in msteps])

    w = 0.34
    gap = 0.04
    ax.bar(x - (w + gap) / 2, dq_8g, width=w, color="#2B5B84", edgecolor="#222222", linewidth=0.5, label="Quality Gain (pp per +8 GB RAM)")
    ax.axhline(0.0, color="#444444", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_xlabel("Incremental Consumer RAM Tier Upgrade")
    ax.set_ylabel("Marginal Quality Gain (pp / +8 GB)", color="#2B5B84")
    ax.set_title("(a) Marginal Return per +8 GB Client RAM")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Align zero lines identically across both y-axes!
    pos_q = max(float(np.max(dq_8g)) * 1.32, 4.0)
    neg_q = min(float(np.min(dq_8g)) - 1.2, -0.5) if float(np.min(dq_8g)) < 0 else 0.0
    pos_s = max(float(np.max(dsave_8g)) * 1.32, 2.0)
    neg_s = (neg_q / pos_q) * pos_s if neg_q < 0 else 0.0
    ax.set_ylim(neg_q, pos_q)

    for i, val in enumerate(dq_8g):
        va = "bottom" if val >= 0 else "top"
        off = 0.25 if val >= 0 else -0.25
        ax.text(x[i] - (w + gap) / 2 - 0.03, val + off, f"{val:+.1f}", ha="center", va=va, fontsize=6.5, color="#1D3E5C")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x + (w + gap) / 2, dsave_8g, width=w, color="#5C8F72", edgecolor="#222222", linewidth=0.5, label="Server B200 Saving ($M/yr per +8 GB)")
    ax2.set_ylabel("Marginal 10M-DAU Saving ($M/yr / +8 GB)", color="#2E6F40")
    ax2.tick_params(axis="y", labelcolor="#2E6F40")
    ax2.set_ylim(neg_s, pos_s)
    for i, val in enumerate(dsave_8g):
        ax2.text(x[i] + (w + gap) / 2 + 0.04, val + 0.08, f"${val:.2f}M", ha="center", va="bottom", fontsize=6.3, color="#1E522E")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.6)

    # ------------------------------------------------------------------
    # Panel (b): Multi-Objective Trade-Off (Server B200 GPUs @ 10M DAU vs Perceived Quality)
    # ------------------------------------------------------------------
    ax = axes[1]
    gpus = np.array([ts[t]["b200_gpus_10m_dau"] for t in ORDERED_TIERS], dtype=float)
    q4 = np.array([ts[t]["perceived_quality_int4"]["mean"] for t in ORDERED_TIERS])
    q4_lo = np.array([ts[t]["perceived_quality_int4"]["ci95_lo"] for t in ORDERED_TIERS])
    q4_hi = np.array([ts[t]["perceived_quality_int4"]["ci95_hi"] for t in ORDERED_TIERS])
    wt_ppl = np.array([ts[t]["real_wt103_ppl_int4"] for t in ORDERED_TIERS])

    # Monolith reference point (331 B200 GPUs, 8B-class reference quality)
    mono_q = float(ts["M6_64G"]["perceived_quality_int4"]["mean"])
    ax.scatter([331], [mono_q], marker="X", s=75, color="#A83838", edgecolor="#222222", linewidth=0.6, zorder=5,
               label="Monolith Cloud Baseline (P1, 0 GB Client)")

    ax.errorbar(gpus, q4, yerr=[q4 - q4_lo, q4_hi - q4], fmt="-o", color="#2B5B84",
                linewidth=1.5, markersize=5.2, capsize=2.8, zorder=4, label="CODECpilot Memory Tiers (8–64 GB)")

    # Crisp non-overlapping leader-line callout positions (data coordinates)
    label_xy = [
        (165, 36.0),   # 8G
        (125, 51.0),   # 16G
        (115, 62.5),   # 24G
        (120, 74.5),   # 32G
        (115, 84.5),   # 48G
        (115, 93.0),   # 64G
    ]
    for i, tid in enumerate(ORDERED_TIERS):
        ram_g = ts[tid]["host_ram_gb"]
        ax.annotate(
            f"{ram_g} GB  (WT103 PPL {wt_ppl[i]:.1f})",
            xy=(gpus[i], q4[i]),
            xytext=label_xy[i],
            fontsize=6.8,
            color="#223344",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#778899", lw=0.6, shrinkA=1, shrinkB=3),
        )

    ax.set_xlim(-5, 365)
    ax.set_ylim(0, 102)  # honest 0–100% scale!
    ax.set_xlabel("Projected B200 Server GPUs Required at 10M DAU (Lower is Better)")
    ax.set_ylabel("Perceived Output Quality — INT4 (%, 95% CI)")
    ax.set_title("(b) Server Fleet Provisioning vs. User-Perceived Quality")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.8)

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig_v4_2_tier_economics_pareto.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size} bytes)")


def main() -> None:
    obj = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    build_fig_v4_1(obj)
    build_fig_v4_2(obj)


if __name__ == "__main__":
    main()

"""Generate a publication-quality vector System Architecture diagram (Fig 1 of CODECpilot)."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#f8f9fa", ec="#2c3e50", lw=1.3, title_color="#1a252f", fontsize=8.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.3, color="#34495e", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#2c3e50", lw=1.5, ls="-", rad=0.0, label_offset=(0, 0.12), fontsize=7.6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=fontsize,
            color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )


def make_architecture_figure(out_dir: str = "paper/figures") -> None:
    plt.rcParams.update({"font.family": "serif", "figure.dpi": 300})
    fig, ax = plt.subplots(figsize=(11.4, 4.35))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Background Zone 1: Edge Copilot+ PC NPU + TPM
    edge_bg = FancyBboxPatch((0.15, 0.25), 5.35, 4.10, boxstyle="round,pad=0.04,rounding_size=0.12",
                             facecolor="#eef5fc", edgecolor="#1f77b4", linewidth=1.6, linestyle="-", zorder=1)
    ax.add_patch(edge_bg)
    ax.text(2.82, 4.16, "EDGE CLIENT (Copilot+ PC: 40–50 TOPS NPU + TPM)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#154360", zorder=2)

    # Background Zone 2: Untrusted WAN Channel
    wan_bg = FancyBboxPatch((5.72, 0.55), 1.56, 3.45, boxstyle="round,pad=0.03,rounding_size=0.10",
                            facecolor="#fef9e7", edgecolor="#d4ac0d", linewidth=1.3, linestyle="--", zorder=1)
    ax.add_patch(wan_bg)
    ax.text(6.50, 4.22, "Untrusted WAN\nBoundary", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7d6608", zorder=2)

    # Background Zone 3: Server GPU Cluster
    srv_bg = FancyBboxPatch((7.50, 0.25), 4.35, 4.10, boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor="#f4ecf7", edgecolor="#7d3c98", linewidth=1.6, linestyle="-", zorder=1)
    ax.add_patch(srv_bg)
    ax.text(9.67, 4.16, "SERVER GPU CLUSTER (Zero-Decryption Inference)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#4a235a", zorder=2)

    # --- EDGE BOXES ---
    draw_box(ax, 0.35, 2.95, 1.55, 0.90, "Multimodal Input", "Text / Vision /\nAudio / Video", fc="#ffffff", ec="#2980b9")
    draw_box(ax, 2.15, 2.95, 1.55, 0.90, "MoE Universal\nEncoder (NPU)", "Modality Router +\nTop-k Experts (INT4)", fc="#d6eaf8", ec="#1f77b4")
    draw_box(ax, 3.92, 2.95, 1.42, 0.90, "Polar Stiefel +\nBilateral Encrypt", r"$U'_t = L_u U_t R_u$" + "\n+ INT4 Entropy Pack", fc="#d1f2eb", ec="#117864")

    # Hardware TPM Key Box (center of edge)
    draw_box(ax, 3.88, 1.72, 1.48, 0.80, "TPM / Pluton Key", r"$\kappa_u, \nu_s \rightarrow (L_u, R_u)$" + "\nClient-resident only", fc="#fadbd8", ec="#c0392b", title_color="#922b21", fontsize=8.3)

    # Edge Return Path
    draw_box(ax, 3.92, 0.48, 1.42, 0.85, "Unpack &\nDecrypt (NPU)", r"$\hat{Y}_t = L_u^\top \hat{Y}'_t R_u^\top$" + "\n(Exact Recovery)", fc="#d1f2eb", ec="#117864")
    draw_box(ax, 2.15, 0.48, 1.55, 0.85, "MoE Universal\nDecoder / Talker", "Parallel K-Token /\nFrame Renderer", fc="#d6eaf8", ec="#1f77b4")
    draw_box(ax, 0.35, 0.48, 1.55, 0.85, "Rendered Output\n+ HITL Feedback", "User Judges " + r"$(y_w, y_l)$" + "\n(Like / Dislike)", fc="#ffffff", ec="#27ae60", title_color="#1e8449")

    # --- SERVER BOXES ---
    draw_box(ax, 7.72, 2.68, 3.90, 1.15, "Equivariant JEPA Predictor (FEGO / BiFEGO)",
             r"$f_\theta(L_u U_b R_u) = L_u f_\theta(U_b) R_u$" + "\nBatched Across Distinct Keys " + r"$\{(L_b,R_b)\}_{b=1}^B$" + "\ncuBLAS + SDPA  |  9.63x Serving Speedup",
             fc="#ebdef0", ec="#7d3c98", title_color="#4a235a", fontsize=8.2)

    draw_box(ax, 7.72, 1.45, 3.90, 0.85, "Zero-Key Encrypted Latent Streamer",
             "Quantizes predicted next concept " + r"$\hat{Y}'_b$" + " (~240 B / 16 tok)\nNo plaintext tokens, pixels, or keys in GPU VRAM",
             fc="#ffffff", ec="#8e44ad", fontsize=8.0)

    draw_box(ax, 7.72, 0.42, 3.90, 0.76, "Key-Invariant Fed-HITL-RL (Encrypted LDPO)",
             r"$\nabla_\theta \mathcal{L}_{\mathrm{LDPO}}(\mathrm{enc}) \equiv \nabla_\theta \mathcal{L}_{\mathrm{LDPO}}(\mathrm{plain})$" + "  (Err " + r"$1.6\times 10^{-9}$" + ")",
             fc="#e8f8f5", ec="#148f77", title_color="#0e6251", fontsize=8.0)

    # --- ARROWS ---
    # Edge Forward
    draw_arrow(ax, 1.90, 3.40, 2.15, 3.40)
    draw_arrow(ax, 3.70, 3.40, 3.92, 3.40)
    # Key -> Encrypt & Decrypt
    draw_arrow(ax, 4.63, 2.52, 4.63, 2.95, color="#c0392b", lw=1.4)
    draw_arrow(ax, 4.63, 1.72, 4.63, 1.33, color="#c0392b", lw=1.4)
    # Uplink across WAN
    draw_arrow(ax, 5.34, 3.40, 7.72, 3.40, label="Uplink Bitstream\nINT4 (4.8–96.6x)\nI(U; U') = 0", color="#117864", lw=2.0, label_offset=(0, 0.0))
    # Server Internal
    draw_arrow(ax, 9.67, 2.68, 9.67, 2.30, color="#7d3c98")
    # Downlink across WAN
    draw_arrow(ax, 7.72, 1.80, 5.34, 0.96, label="Downlink\nEncrypted\nConcept (~240B)", color="#7d3c98", lw=2.0, rad=-0.08, label_offset=(0, 0.16))
    # Edge Return
    draw_arrow(ax, 3.92, 0.90, 3.70, 0.90)
    draw_arrow(ax, 2.15, 0.90, 1.90, 0.90)
    # HITL Feedback Loop across bottom
    draw_arrow(ax, 1.12, 0.48, 7.72, 0.62, label="Encrypted Preference Pair (Y'_w, Y'_l) or FedAvg Delta (Zero Plaintext)", color="#148f77", lw=1.5, ls="--", rad=0.06, label_offset=(0.6, -0.22), fontsize=7.5)
    # Fed-LDPO -> Server JEPA update
    draw_arrow(ax, 11.62, 0.80, 11.62, 3.10, label="Align\nθ", color="#148f77", lw=1.5, ls="--", rad=0.22, label_offset=(0.15, 0.0), fontsize=7.5)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "fig0_architecture.pdf", bbox_inches="tight")
    fig.savefig(out / "fig0_architecture.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram to {out / 'fig0_architecture.pdf'}")


if __name__ == "__main__":
    make_architecture_figure()

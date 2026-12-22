"""CLI entrypoints for Embedding Streaming / CODECpilot.

Installed console scripts (see ``pyproject.toml``):
  - ``codecpilot-verify`` : Verify Theorems 1--4, Prop. 1, hardware, and JSON artifacts
  - ``codecpilot-manova`` : Print pre-registered MANOVA summary tables
  - ``codecpilot-tiers``  : Inspect the 6 system-memory-scaled client tiers (8--64 GB)
  - ``codecpilot-demo``   : Run a self-contained encrypted embedding streaming demo
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def verify_cli() -> None:
    from codecpilot.verify import main as verify_main

    sys.exit(verify_main())


def manova_cli() -> None:
    from codecpilot.manova import main as manova_main

    sys.exit(manova_main())


def demo_cli() -> None:
    """Run a quick, self-contained encrypted embedding streaming demonstration."""
    from codecpilot.crypto import stiefel_soft_whiten
    from codecpilot.pipeline import EmbeddingStreamingPipeline

    torch.manual_seed(42)
    pipe = EmbeddingStreamingPipeline.for_host_ram(ram_gb=32, d_in=512)
    x = torch.randn(1, 8, 512, device=pipe.device)

    # 1. Exact zero-decryption equivariance check (unquantized FP32)
    with torch.no_grad():
        u_plain, _ = pipe.client_bridge.encode_polar_ste(x)
        codec = pipe.key_manager.get_codec(concept_index=0)
        y_plain = pipe.server_infer_encrypted(stiefel_soft_whiten(u_plain, alpha=1.0))
        y_dec = codec.decrypt(pipe.server_infer_encrypted(codec.encrypt(u_plain, add_noise=False)))
        rel_err = (y_plain - y_dec).norm().item() / y_plain.norm().clamp(min=1e-8).item()

    # 2. Full INT4 quantized encrypted round trip + W=8 epoch rotation
    _, m_ep0 = pipe.run_roundtrip(x, concept_index=0, wire_bits=4)
    _, m_ep1 = pipe.run_roundtrip(x, concept_index=8, wire_bits=2)

    print("=" * 72)
    print("  Embedding Streaming — CODECpilot Reference Pipeline Demo")
    print("=" * 72)
    print(f"  Device              : {pipe.device}")
    print(f"  Selected RAM Tier   : {m_ep0.tier_id} ({m_ep0.host_ram_gb} GB host RAM)")
    print(f"  Zero-Decryption Err : {rel_err:.2e}  (Theorem 3 exact equivariance)")
    print(f"  Ciphertext SV-CV    : {m_ep0.sv_cv:.6f}  (Theorem 2 flat Stiefel spectrum)")
    print(f"  INT4 Stream (Ep 0)  : {m_ep0.bytes_per_token:5.2f} B/tok | Client {m_ep0.client_ms:.2f} ms | Server {m_ep0.server_ms:.2f} ms")
    print(f"  INT2 Stream (Ep 1)  : {m_ep1.bytes_per_token:5.2f} B/tok | TPM Rotations: {pipe.key_manager.rotation_count}")
    print(f"  Server VRAM Relief  : {m_ep0.server_vram_reduction_x:.2f}x (B=16, native context)")
    print("=" * 72)


if __name__ == "__main__":
    demo_cli()

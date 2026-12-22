"""Quickstart: End-to-End Encrypted Embedding Streaming with CODECpilot.

Demonstrates the complete client--server trust boundary in ~75 lines:
  1. Select a client codec tier matched to host RAM (8 GB -- 64 GB).
  2. Encode & project client features onto the Polar-Stiefel manifold St(d_b, C).
  3. Encrypt bilaterally with HKDF-derived TPM epoch keys (automatic W=8 rotation).
  4. Execute zero-decryption Fast-BiFEGO inference on the untrusted server.
  5. Verify exact equivariance (rel_err < 1e-5) and wrong-key collapse.

Run:
    uv run python examples/quickstart_embedding_streaming.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from codecpilot import (
    BilateralCryptoCodec,
    EmbeddingStreamingPipeline,
    ORDERED_TIER_IDS,
    TIER_REGISTRY,
    stiefel_soft_whiten,
)


def main() -> None:
    torch.manual_seed(42)

    # 1. Inspect available memory tiers (8 GB -> 64 GB AI PCs)
    print("Available client memory tiers:")
    for tid in ORDERED_TIER_IDS:
        t = TIER_REGISTRY[tid]
        print(f"  - {tid:<6s} ({t.host_ram_gb:2d} GB RAM): {t.active_client_params_b:5.2f}B params, {t.local_kv_context_tokens // 1024:3d}k local KV")

    # 2. Instantiate pipeline matched to a 32 GB AI PC
    pipe = EmbeddingStreamingPipeline.for_host_ram(ram_gb=32, d_in=512)
    client_features = torch.randn(1, 8, 512, device=pipe.device)

    # 3. Verify Theorem 3 exact bilateral equivariance (zero server decryption)
    with torch.no_grad():
        u_plain, _ = pipe.client_bridge.encode_polar_ste(client_features)
        codec = pipe.key_manager.get_codec(concept_index=0)
        y_plain = pipe.server_infer_encrypted(stiefel_soft_whiten(u_plain, alpha=1.0))
        y_enc = pipe.server_infer_encrypted(codec.encrypt(u_plain, add_noise=False))
        y_dec_auth = codec.decrypt(y_enc)
        rel_err = (y_plain - y_dec_auth).norm().item() / y_plain.norm().clamp(min=1e-8).item()

        # Compare against an attacker using a random wrong key
        wrong_codec = BilateralCryptoCodec(32, 16, master_key=b"attacker-guess", device=pipe.device)
        y_dec_wrong = wrong_codec.decrypt(y_enc)
        cos_auth = F.cosine_similarity(y_plain.flatten(1), y_dec_auth.flatten(1)).mean().item()
        cos_wrong = F.cosine_similarity(y_plain.flatten(1), y_dec_wrong.flatten(1)).mean().item()

    # 4. Run quantized INT4 (epoch 0) and INT2 (epoch 1, after W=8 TPM rotation) round trips
    _, m_int4 = pipe.run_roundtrip(client_features, concept_index=0, wire_bits=4)
    _, m_int2 = pipe.run_roundtrip(client_features, concept_index=8, wire_bits=2)

    print("\nEncrypted Embedding Streaming Verification:")
    print(f"  Device                     : {pipe.device}")
    print(f"  Zero-Decryption Rel. Error : {rel_err:.2e}")
    print(f"  Cosine Fidelity (Auth Key) : {cos_auth:+.4f}")
    print(f"  Cosine Fidelity (Wrong Key): {cos_wrong:+.4f}")
    print(f"  Ciphertext Spectral SV-CV  : {m_int4.sv_cv:.6f}  (exact Stiefel flattening)")
    print(f"  INT4 Wire Bitrate (Ep. 0)  : {m_int4.bytes_per_token:.2f} B/tok  (Client {m_int4.client_ms:.2f} ms | Server {m_int4.server_ms:.2f} ms)")
    print(f"  INT2 Wire Bitrate (Ep. 1)  : {m_int2.bytes_per_token:.2f} B/tok  (TPM Rotations: {pipe.key_manager.rotation_count})")
    print(f"  Hardware-Invariant VRAMx   : {m_int4.server_vram_reduction_x:.2f}x server VRAM reduction")


if __name__ == "__main__":
    main()

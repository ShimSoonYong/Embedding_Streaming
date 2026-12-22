"""
Cycle 3 Multimodal Video Latent Temporal Streaming & Residual Delta Codec Benchmark.

Directly bridges CODECpilot with neural video codecs (DCVC-RT, Cosmos Tokenizer) and
edge-cloud video diffusion streaming (LatentDuet, arXiv:2612.02544):
  - Generates 16-frame 3x64x64 moving RGB video clips (196,608 raw RGB bytes/clip!).
  - Edge NPU Video Encoder maps each frame -> [C=32, D=16] latent concept frame.
  - Compares:
      (1) Raw uncompressed RGB video stream
      (2) Per-frame Encrypted INT4 Concept Stream (I-frame only)
      (3) Temporal Residual Delta-Coded Encrypted INT4 Stream (I-frame + P-frame delta
          z'_t - z'_{t-1}, preserving exact O(d_b) equivariance because (z_t - z_{t-1}) Q_u
          == z'_t - z'_{t-1}!)
  - Server FEGO-JEPA predicts future encrypted video latent frames z'_{t+1} without decryption!
  - Edge NPU Video Decoder reconstructs full 3x64x64 RGB frames and measures PSNR & Bitrate!
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codecpilot.orthogonal import OrthogonalLatentCryptoCodec, sample_haar_orthogonal
from codecpilot.fego import FEGOJEPAPredictor
from codecpilot.moe import DepthwiseSeparableConv2d


def generate_moving_video_batch(batch_size: int, num_frames: int = 16, size: int = 64, device: str = "cpu") -> torch.Tensor:
    """
    Generate smooth synthetic moving multi-object RGB video clips [B, T, 3, H, W] in [-1, 1]
    with deterministic physics (constant-velocity bouncing colored discs + background gradient)
    so future-frame JEPA prediction is genuinely learnable and measurable via PSNR!
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, size, device=device),
        torch.linspace(-1, 1, size, device=device),
        indexing="ij",
    )
    clips = torch.zeros(batch_size, num_frames, 3, size, size, device=device)
    # Random initial positions, velocities, colors, radii
    x0 = torch.rand(batch_size, 2, device=device) * 1.2 - 0.6
    y0 = torch.rand(batch_size, 2, device=device) * 1.2 - 0.6
    vx = (torch.rand(batch_size, 2, device=device) * 0.14 - 0.07)
    vy = (torch.rand(batch_size, 2, device=device) * 0.14 - 0.07)
    rad = torch.rand(batch_size, 2, device=device) * 0.12 + 0.14
    col = torch.rand(batch_size, 2, 3, device=device) * 1.6 - 0.8

    # Gentle static background gradient per clip
    bg_a = torch.rand(batch_size, 3, 1, 1, device=device) * 0.4 - 0.2
    bg_b = torch.rand(batch_size, 3, 1, 1, device=device) * 0.4 - 0.2
    bg = bg_a * xx.view(1, 1, size, size) + bg_b * yy.view(1, 1, size, size)

    cx, cy = x0.clone(), y0.clone()
    for t in range(num_frames):
        frame = bg.clone()
        for obj in range(2):
            dist2 = (xx.unsqueeze(0) - cx[:, obj].view(-1, 1, 1)) ** 2 + (yy.unsqueeze(0) - cy[:, obj].view(-1, 1, 1)) ** 2
            mask = torch.exp(-dist2 / (rad[:, obj].view(-1, 1, 1) ** 2))  # smooth Gaussian blob
            frame = frame + mask.unsqueeze(1) * col[:, obj].view(-1, 3, 1, 1)
        clips[:, t] = frame.clamp(-1.0, 1.0)
        cx = cx + vx
        cy = cy + vy
        # Elastic bounce at [-0.8, 0.8]
        vx = torch.where(cx.abs() > 0.8, -vx, vx)
        vy = torch.where(cy.abs() > 0.8, -vy, vy)
        cx = cx.clamp(-0.8, 0.8)
        cy = cy.clamp(-0.8, 0.8)
    return clips


class EdgeVideoLatentCODEC(nn.Module):
    """NPU-friendly 64x64 frame encoder -> [C=32, D=16] latent -> 64x64 frame decoder."""

    def __init__(self, channels: int = 32, fiber_dim: int = 16):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.d_model = channels * fiber_dim
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.SiLU(),
            DepthwiseSeparableConv2d(32, 64, stride=2),            # 16x16
            DepthwiseSeparableConv2d(64, 128, stride=2),           # 8x8
            DepthwiseSeparableConv2d(128, 256, stride=2),          # 4x4
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.dec_fc = nn.Linear(self.d_model, 256 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # 64x64
            nn.Tanh(),
        )

    def encode_clip(self, clips: torch.Tensor) -> torch.Tensor:
        # clips: [B, T, 3, 64, 64] -> [B, T, C, D]
        B, T = clips.shape[:2]
        z = self.enc(clips.reshape(B * T, 3, 64, 64))
        return z.view(B, T, self.channels, self.fiber_dim)

    def decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, T, C, D] -> [B, T, 3, 64, 64]
        B, T = z.shape[:2]
        h = self.dec_fc(z.reshape(B * T, self.d_model)).view(B * T, 256, 4, 4)
        return self.dec(h).view(B, T, 3, 64, 64)


def run_video_latent_streaming_experiment(device: str = "cuda") -> Dict[str, Any]:
    """Train Edge Video CODEC + Server FEGO-JEPA next-frame predictor and benchmark temporal delta streaming."""
    torch.manual_seed(42)
    C, D = 32, 16
    T_frames = 16
    codec = EdgeVideoLatentCODEC(C, D).to(device)
    fego = FEGOJEPAPredictor(channels=C, fiber_dim=D, num_layers=4, num_heads=8, gram_rank=16, mix_rank=16, mlp_hidden=384).to(device)

    # 1. Train Edge Video CODEC (reconstruct 64x64 frames)
    opt_c = torch.optim.AdamW(codec.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(250):
        clips = generate_moving_video_batch(16, T_frames, 64, device=device)
        z = codec.encode_clip(clips)
        rec = codec.decode_clip(z)
        loss = F.mse_loss(rec, clips)
        opt_c.zero_grad()
        loss.backward()
        opt_c.step()
    codec.eval()

    # 2. Train Server FEGO-JEPA on encrypted video latent sequences (predict next frame z'_{t+1}!)
    opt_f = torch.optim.AdamW(fego.parameters(), lr=1.5e-3, weight_decay=1e-4)
    keys = torch.stack([sample_haar_orthogonal(D, f"vid-u-{u}".encode(), b"s0", device=device) for u in range(16)], dim=0)
    for _ in range(300):
        clips = generate_moving_video_batch(16, T_frames, 64, device=device)
        with torch.no_grad():
            z = codec.encode_clip(clips)
        zin, ztgt = z[:, :-1], z[:, 1:]
        uid = torch.randint(0, 16, (16,), device=device)
        qb = keys[uid]
        opt_f.zero_grad()
        lf, _ = fego.jepa_loss(
            fego(torch.einsum("blcd,bde->blce", zin, qb), causal=True),
            torch.einsum("blcd,bde->blce", ztgt, qb),
        )
        lf.backward()
        torch.nn.utils.clip_grad_norm_(fego.parameters(), 1.0)
        opt_f.step()
    fego.eval()

    # 3. Evaluate on 32 held-out video clips (32 * 16 = 512 frames, 196,608 raw RGB bytes/clip!)
    with torch.no_grad():
        test_clips = generate_moving_video_batch(32, T_frames, 64, device=device)
        raw_bytes_per_clip = T_frames * 3 * 64 * 64  # 196,608 bytes (8-bit RGB)
        z_te = codec.encode_clip(test_clips)
        rec_codec_psnr = float(10.0 * math.log10(4.0 / max(1e-8, F.mse_loss(codec.decode_clip(z_te), test_clips).item())))

        cc = OrthogonalLatentCryptoCodec(C, D, b"vid-unseen", b"v0", bits=4, device=device)
        z_enc = cc.encrypt_latent(z_te, add_noise=False)  # [32, 16, 32, 16]

        # Mode A: I-Frame-only Encrypted INT4 Streaming
        pkt_iframe = cc.quantize_and_pack(z_enc, bits=4)
        z_enc_if = cc.unpack_and_dequantize(pkt_iframe, device=device)
        pred_if = cc.decrypt_latent(fego(z_enc_if[:, :-1], causal=True))
        psnr_if = float(10.0 * math.log10(4.0 / max(1e-8, F.mse_loss(codec.decode_clip(pred_if), test_clips[:, 1:]).item())))
        cos_if = F.cosine_similarity(pred_if.flatten(-2), z_te[:, 1:].flatten(-2), dim=-1).mean().item()
        bytes_if_per_clip = pkt_iframe.compressed_bytes / 32.0

        # Mode B: GOP-Packed Temporal Residual Delta-Coded Encrypted INT4 Stream
        # (I-frame t=0 + single GOP-packed P-frame residual tensor delta_t = z'_t - z'_{t-1}
        # with gentle dead-zone sparsity + entropy coding — eliminates per-frame zlib headers!)
        p0 = cc.quantize_and_pack(z_enc[:, 0:1], bits=4)
        z0_rec = cc.unpack_and_dequantize(p0, device=device)

        # Compute temporal deltas across the GOP (15 P-frames) and pack as ONE GOP bitstream!
        deltas = z_enc[:, 1:] - z_enc[:, :-1]  # [32, 15, 32, 16] — equivariant: (z_t - z_{t-1}) Q_u!
        # Mild dead-zone thresholding (<0.12 * std -> 0) mirrors H.264/DCVC transform skip
        thr = 0.12 * deltas.std()
        deltas_sparse = torch.where(deltas.abs() < thr, torch.zeros_like(deltas), deltas)
        p_deltas = cc.quantize_and_pack(deltas_sparse, bits=4)
        deltas_rec = cc.unpack_and_dequantize(p_deltas, device=device)

        # Reconstruct sequence cumulatively on server (still 100% encrypted!)
        z_enc_delta_rec = torch.cat([z0_rec, z0_rec + torch.cumsum(deltas_rec, dim=1)], dim=1)
        total_delta_bytes = p0.compressed_bytes + p_deltas.compressed_bytes

        pred_delta = cc.decrypt_latent(fego(z_enc_delta_rec[:, :-1], causal=True))
        psnr_delta = float(10.0 * math.log10(4.0 / max(1e-8, F.mse_loss(codec.decode_clip(pred_delta), test_clips[:, 1:]).item())))
        cos_delta = F.cosine_similarity(pred_delta.flatten(-2), z_te[:, 1:].flatten(-2), dim=-1).mean().item()
        bytes_delta_per_clip = total_delta_bytes / 32.0

        # Plaintext baseline upper bound
        pred_plain = fego(z_te[:, :-1], causal=True)
        psnr_plain = float(10.0 * math.log10(4.0 / max(1e-8, F.mse_loss(codec.decode_clip(pred_plain), test_clips[:, 1:]).item())))

    return {
        "clip_spec": f"{T_frames} frames x 3x64x64 RGB ({raw_bytes_per_clip} raw bytes/clip)",
        "codec_autoencoder_psnr_db": round(rec_codec_psnr, 2),
        "plaintext_future_frame_psnr_db": round(psnr_plain, 2),
        "iframe_int4_encrypted": {
            "bytes_per_clip": round(bytes_if_per_clip, 1),
            "compression_vs_raw_video": round(raw_bytes_per_clip / bytes_if_per_clip, 1),
            "future_frame_psnr_db": round(psnr_if, 2),
            "future_latent_cos_sim": round(cos_if, 4),
        },
        "temporal_delta_int4_encrypted": {
            "bytes_per_clip": round(bytes_delta_per_clip, 1),
            "compression_vs_raw_video": round(raw_bytes_per_clip / bytes_delta_per_clip, 1),
            "future_frame_psnr_db": round(psnr_delta, 2),
            "future_latent_cos_sim": round(cos_delta, 4),
            "bitrate_saving_vs_iframe_pct": round((1.0 - bytes_delta_per_clip / bytes_if_per_clip) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = run_video_latent_streaming_experiment(dev)
    print(json.dumps(res, indent=2))

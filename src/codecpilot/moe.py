"""
Edge-Resident MoE Universal Multimodal Embedding CODEC (CODECpilot Edge Engine).

Architecture:
- Modality-Routed Mixture-of-Experts (MoE) Universal Encoder:
    * Text Expert (Concept-chunk encoder: maps token chunk -> C x d_b concept embedding)
    * Vision Expert (NPU-friendly MobileNet-style depthwise separable conv patch encoder -> C x d_b)
    * Audio Expert (1D Mel-spectrogram depthwise separable conv encoder -> C x d_b)
    * Lightweight Modality + Semantic Router selecting top-k experts (active params stay tiny!)
- Modality-Routed MoE Universal Decoder ("Universal Talker / Renderer"):
    * Text Talker Decoder (maps decrypted concept embedding -> chunk token logits)
    * Vision Decoder (maps decrypted concept embedding -> image/class/patch reconstruction)
    * Audio Decoder (maps decrypted concept embedding -> audio frame/class reconstruction)
- Designed explicitly to be compute-bound, quantization-friendly (INT8/INT4), and
  directly exportable to ONNX / OpenVINO for Intel AI Boost NPU execution!
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Module):
    """NPU-friendly block (inspired by AutoNeural / MobileNetV5) avoiding brittle ViT ops."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DepthwiseSeparableConv1d(nn.Module):
    """NPU-friendly 1D audio spectrogram encoder block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, in_ch, 5, stride=stride, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(),
            nn.Conv1d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TextConceptEncoderExpert(nn.Module):
    """
    Compresses a chunk of K tokens (e.g., K=8 or K=16 tokens = 1 semantic concept)
    into a single compact concept embedding of shape [C, d_b].
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        chunk_size: int = 8,
        embed_dim: int = 256,
        out_dim: int = 512,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, chunk_size, embed_dim) * 0.02)
        self.mixer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(embed_dim * chunk_size, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, token_chunks: torch.Tensor) -> torch.Tensor:
        # token_chunks: [B, L, K] -> [B, L, out_dim]
        B, L, K = token_chunks.shape
        x = self.tok_emb(token_chunks) + self.pos_emb[:, :K, :].unsqueeze(0)
        x = x + self.mixer(x)
        flat = x.reshape(B, L, K * x.shape[-1])
        return self.pool_proj(flat)


class TextConceptDecoderExpert(nn.Module):
    """
    Non-autoregressive / parallel chunk Talker decoder:
    Decodes 1 decrypted concept vector [out_dim] -> K token logits in a single NPU pass!
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        chunk_size: int = 8,
        in_dim: int = 512,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.vocab_size = vocab_size
        self.expand = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * chunk_size),
            nn.SiLU(),
        )
        self.refine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, L, in_dim] -> logits [B, L, K, vocab_size]
        B, L, _ = z.shape
        h = self.expand(z).view(B, L, self.chunk_size, -1)
        h = h + self.refine(h)
        return self.lm_head(h)


class VisionEncoderExpert(nn.Module):
    """NPU-friendly depthwise-separable vision encoder: [B, 3, 32, 32] -> [B, out_dim]."""

    def __init__(self, in_channels: int = 3, out_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.stages = nn.Sequential(
            DepthwiseSeparableConv2d(32, 64, stride=2),
            DepthwiseSeparableConv2d(64, 128, stride=2),
            DepthwiseSeparableConv2d(128, 256, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(images)).flatten(1)
        return self.proj(h)


class VisionDecoderExpert(nn.Module):
    """Lightweight NPU vision decoder: [B, in_dim] -> [B, 3, 32, 32] + optional class logits."""

    def __init__(self, in_dim: int = 512, out_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(in_dim, 256 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, out_channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )
        self.cls_head = nn.Linear(in_dim, num_classes)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(z).view(-1, 256, 4, 4)
        return self.up(h), self.cls_head(z)


class AudioEncoderExpert(nn.Module):
    """NPU-friendly 1D spectrogram encoder: [B, 64, 64] -> [B, out_dim]."""

    def __init__(self, n_mels: int = 64, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            DepthwiseSeparableConv1d(n_mels, 128, stride=2),
            DepthwiseSeparableConv1d(128, 256, stride=2),
            DepthwiseSeparableConv1d(256, 256, stride=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim))

    def forward(self, specs: torch.Tensor) -> torch.Tensor:
        h = self.net(specs).flatten(1)
        return self.proj(h)


class AudioDecoderExpert(nn.Module):
    """Lightweight NPU audio decoder: [B, in_dim] -> [B, 64, 64] spectrogram."""

    def __init__(self, in_dim: int = 512, n_mels: int = 64):
        super().__init__()
        self.fc = nn.Linear(in_dim, 256 * 8)
        self.up = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose1d(64, n_mels, 4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 256, 8)
        return self.up(h)


class MoELatentRefiner(nn.Module):
    """
    Sparse Top-k Mixture-of-Experts projection shared inside the Universal Embedding CODEC.
    Allows scaling semantic specialization along the expert axis (MoEMB-style) while
    activating only top-k experts per concept packet on the edge NPU.
    """

    def __init__(self, d_model: int = 512, num_experts: int = 4, top_k: int = 2, expert_hidden: int = 256):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, expert_hidden),
                    nn.SiLU(),
                    nn.Linear(expert_hidden, d_model),
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [..., d_model]
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        out = torch.zeros_like(flat)
        for e_idx, expert in enumerate(self.experts):
            mask = (topk_idx == e_idx)  # [N, k]
            if mask.any():
                sample_idx, k_pos = torch.where(mask)
                w = topk_vals[sample_idx, k_pos].unsqueeze(-1)
                out.index_add_(0, sample_idx, w * expert(flat[sample_idx]))

        # Load-balancing auxiliary loss
        avg_prob = probs.mean(dim=0)
        one_hot = F.one_hot(topk_idx[:, 0], self.num_experts).float().mean(dim=0)
        aux_loss = self.num_experts * (avg_prob * one_hot).sum()
        return (flat + out).view(orig_shape), aux_loss


class UniversalMoECODEC(nn.Module):
    """
    Complete Edge-Side CODECpilot Universal Multimodal Embedding CODEC.
    Routes inputs by modality (text / vision / audio) + sparse MoE semantic experts,
    and outputs latent tensors shaped [B, L, C, d_b] ready for Orthogonal Encryption.
    """

    def __init__(
        self,
        channels: int = 16,
        fiber_dim: int = 32,
        vocab_size: int = 4096,
        chunk_size: int = 8,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.d_model = channels * fiber_dim

        self.text_enc = TextConceptEncoderExpert(vocab_size, chunk_size, 256, self.d_model)
        self.vision_enc = VisionEncoderExpert(3, self.d_model)
        self.audio_enc = AudioEncoderExpert(64, self.d_model)
        self.enc_moe = MoELatentRefiner(self.d_model, num_experts=num_experts, top_k=top_k)

        self.dec_moe = MoELatentRefiner(self.d_model, num_experts=num_experts, top_k=top_k)
        self.text_dec = TextConceptDecoderExpert(vocab_size, chunk_size, self.d_model, 256)
        self.vision_dec = VisionDecoderExpert(self.d_model, 3, num_classes=10)
        self.audio_dec = AudioDecoderExpert(self.d_model, 64)

    def encode(self, x: torch.Tensor, modality: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if modality == "text":
            h = self.text_enc(x)  # [B, L, d_model]
        elif modality == "vision":
            h = self.vision_enc(x).unsqueeze(1)  # [B, 1, d_model]
        elif modality == "audio":
            h = self.audio_enc(x).unsqueeze(1)  # [B, 1, d_model]
        else:
            raise ValueError(f"Unknown modality: {modality}")

        h, aux_loss = self.enc_moe(h)
        B, L, _ = h.shape
        return h.view(B, L, self.channels, self.fiber_dim), aux_loss

    def decode(self, z: torch.Tensor, modality: str):
        B, L, C, D = z.shape
        h = z.reshape(B, L, C * D)
        h, aux_loss = self.dec_moe(h)
        if modality == "text":
            return self.text_dec(h), aux_loss
        elif modality == "vision":
            img, cls_logits = self.vision_dec(h[:, 0])
            return (img, cls_logits), aux_loss
        elif modality == "audio":
            return self.audio_dec(h[:, 0]), aux_loss
        else:
            raise ValueError(f"Unknown modality: {modality}")

    def parameter_breakdown(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        active_text = sum(
            p.numel()
            for m in [self.text_enc, self.text_dec, self.enc_moe.router, self.dec_moe.router]
            for p in m.parameters()
        ) + 2 * sum(p.numel() for p in self.enc_moe.experts[0].parameters()) * 2
        active_vision = sum(
            p.numel()
            for m in [self.vision_enc, self.vision_dec, self.enc_moe.router, self.dec_moe.router]
            for p in m.parameters()
        ) + 2 * sum(p.numel() for p in self.enc_moe.experts[0].parameters()) * 2
        return {
            "total_params": total,
            "active_text_codec_params": active_text,
            "active_vision_codec_params": active_vision,
            "est_int4_total_mb": round(total * 0.5 / 1e6, 2),
            "est_int4_active_text_mb": round(active_text * 0.5 / 1e6, 2),
        }


class StaticNPUExportWrapper(nn.Module):
    """
    Static-graph NPU-exportable wrapper (for OpenVINO NPU / ONNX) executing:
    Dense Vision/Concept Encoding + Orthogonal Key Rotation + Quantized Projection.
    Avoids dynamic sparse scatter ops unsupported on static-graph NPUs.
    """

    def __init__(self, channels: int = 16, fiber_dim: int = 32):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.d_model = channels * fiber_dim
        self.vision_enc = VisionEncoderExpert(3, self.d_model)
        self.expert_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        # Fixed orthogonal key buffer (loaded from TPM at session init)
        q = torch.linalg.qr(torch.randn(fiber_dim, fiber_dim))[0]
        self.register_buffer("Q", q)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        h = self.vision_enc(img)
        h = h + self.expert_proj(h)
        z = h.view(-1, self.channels, self.fiber_dim)
        return torch.matmul(z, self.Q)

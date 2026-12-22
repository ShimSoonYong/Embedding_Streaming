"""High-level Client--Server Embedding Streaming pipeline for rapid prototyping and forking.

Separates client-only state (codec weights, Polar-Stiefel projection, TPM key manager)
from stateless zero-decryption server inference (``server_infer_encrypted``), making
the cryptographic trust boundary explicit in code.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from codecpilot.bifego import FastBiFEGOJEPAPredictor
from codecpilot.crypto import SessionKeyManager, quantize_per_concept
from codecpilot.memory_tiers import (
    MemoryTierSpec,
    PolarSTEBridge,
    compute_exact_tier_memory_accounting,
    select_tier_for_ram,
)


@dataclass(frozen=True)
class EncryptedStreamPacket:
    """Wire packet transmitted across the untrusted client--server boundary."""

    ciphertext: torch.Tensor
    epoch: int
    wire_bits: int
    compressed_bytes: int
    sv_cv: float


@dataclass(frozen=True)
class StreamRoundTripMetrics:
    """Telemetry produced by a single end-to-end encrypted streaming round trip."""

    tier_id: str
    host_ram_gb: int
    wire_bits: int
    epoch: int
    bytes_per_concept: float
    bytes_per_token: float
    sv_cv: float
    client_ms: float
    server_ms: float
    server_vram_reduction_x: float


class EmbeddingStreamingPipeline:
    """End-to-end client--server encrypted embedding streaming pipeline.

    Example::

        pipe = EmbeddingStreamingPipeline.for_host_ram(ram_gb=32, d_in=512)
        x = torch.randn(1, 8, 512)
        decoded, metrics = pipe.run_roundtrip(x, wire_bits=4)
    """

    def __init__(
        self,
        tier: MemoryTierSpec,
        d_in: int = 512,
        channels: int = 32,
        fiber_dim: int = 16,
        client_id: str = "demo-client",
        root_secret: bytes = b"tpm-2.0-sealed-demo-root-key-256b",
        rotation_window: int = 8,
        dp_sigma: float = 0.0,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.tier = tier
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.channels = channels
        self.fiber_dim = fiber_dim

        # Client-side components (resident on consumer AI PC RAM/NPU/CPU)
        self.client_bridge = PolarSTEBridge(
            d_in=d_in,
            channels=channels,
            fiber_dim=fiber_dim,
            hidden_dim=min(512, tier.talker_hidden_dim),
            num_blocks=min(3, tier.talker_num_blocks),
        ).to(self.device).eval()

        self.key_manager = SessionKeyManager(
            root_secret=root_secret,
            client_id=client_id,
            channels=channels,
            fiber_dim=fiber_dim,
            rotation_window=rotation_window,
            stiefel_alpha=1.0,
            dp_sigma=dp_sigma,
            device=self.device,
        )

        # Server-side zero-decryption equivariant trunk (never receives keys)
        self.server_trunk = FastBiFEGOJEPAPredictor(
            channels=channels,
            fiber_dim=fiber_dim,
            num_layers=max(2, min(4, tier.server_trunk_layers)),
            num_heads=4,
            num_slots=4,
            ternary_slots=2,
        ).to(self.device).eval()

    @classmethod
    def for_host_ram(
        cls,
        ram_gb: int,
        d_in: int = 512,
        **kwargs: object,
    ) -> "EmbeddingStreamingPipeline":
        """Instantiate the recommended tier configuration for a host RAM size (8--64 GB)."""
        tier = select_tier_for_ram(ram_gb)
        return cls(tier=tier, d_in=d_in, **kwargs)  # type: ignore[arg-type]

    @torch.no_grad()
    def client_encode_and_encrypt(
        self,
        features: torch.Tensor,
        concept_index: int = 0,
        wire_bits: int = 4,
    ) -> EncryptedStreamPacket:
        """Client boundary: encode -> Polar-Stiefel project -> encrypt -> quantize."""
        features = features.to(self.device)
        u_stiefel, _ = self.client_bridge.encode_polar_ste(features)
        codec = self.key_manager.get_codec(concept_index)
        u_enc = codec.encrypt(u_stiefel, add_noise=(self.key_manager.dp_sigma > 0.0))
        u_wire = quantize_per_concept(u_enc, bits=wire_bits)

        # Measure spectral flatness SV-CV on the first concept
        sv = torch.linalg.svdvals(u_enc[0, 0]).float()
        sv_cv = float((sv.std() / sv.mean().clamp(min=1e-8)).item())

        # Measure realistic zlib-compressed wire payload size
        qmax = float((1 << (wire_bits - 1)) - 1)
        scale = u_enc.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6) / qmax
        q_int = torch.clamp(torch.round(u_enc / scale), -qmax, qmax).to(torch.int8).cpu().numpy()
        compressed_bytes = len(zlib.compress(q_int.tobytes(), level=6))

        return EncryptedStreamPacket(
            ciphertext=u_wire,
            epoch=self.key_manager.epoch_for_step(concept_index),
            wire_bits=wire_bits,
            compressed_bytes=compressed_bytes,
            sv_cv=sv_cv,
        )

    @torch.no_grad()
    def server_infer_encrypted(self, ciphertext: torch.Tensor) -> torch.Tensor:
        """Untrusted server boundary: executes Fast-BiFEGO directly on ciphertexts (zero keys)."""
        return self.server_trunk(ciphertext)

    @torch.no_grad()
    def client_decrypt_and_decode(
        self,
        encrypted_pred: torch.Tensor,
        concept_index: int = 0,
        wire_bits: int = 4,
    ) -> torch.Tensor:
        """Client boundary: dequantize -> bilateral decrypt -> local decoder."""
        pred_q = quantize_per_concept(encrypted_pred, bits=wire_bits)
        codec = self.key_manager.get_codec(concept_index)
        u_dec = codec.decrypt(pred_q)
        return self.client_bridge.decode(u_dec)

    @torch.no_grad()
    def run_roundtrip(
        self,
        features: torch.Tensor,
        concept_index: int = 0,
        wire_bits: int = 4,
    ) -> Tuple[torch.Tensor, StreamRoundTripMetrics]:
        """Run a full Client -> Server -> Client encrypted round trip with timing telemetry."""
        t0 = time.perf_counter()
        packet = self.client_encode_and_encrypt(features, concept_index=concept_index, wire_bits=wire_bits)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        enc_pred = self.server_infer_encrypted(packet.ciphertext)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        decoded = self.client_decrypt_and_decode(enc_pred, concept_index=concept_index, wire_bits=wire_bits)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        num_concepts = max(1, features.shape[0] * features.shape[1])
        bytes_per_concept = packet.compressed_bytes / float(num_concepts)
        mem = compute_exact_tier_memory_accounting(self.tier, batch_B=16)

        metrics = StreamRoundTripMetrics(
            tier_id=self.tier.tier_id,
            host_ram_gb=self.tier.host_ram_gb,
            wire_bits=wire_bits,
            epoch=packet.epoch,
            bytes_per_concept=round(bytes_per_concept, 2),
            bytes_per_token=round(bytes_per_concept / self.tier.concept_chunk_k, 2),
            sv_cv=round(packet.sv_cv, 6),
            client_ms=round(((t1 - t0) + (t3 - t2)) * 1000.0, 3),
            server_ms=round((t2 - t1) * 1000.0, 3),
            server_vram_reduction_x=mem["srv_vram_saving_x"],
        )
        return decoded, metrics


__all__ = [
    "EmbeddingStreamingPipeline",
    "EncryptedStreamPacket",
    "StreamRoundTripMetrics",
]

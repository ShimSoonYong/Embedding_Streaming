"""
Hardware-Keyed Orthogonal Latent Encryption & FCM-Style Concept Compression Codec.

Implements:
1. Haar-uniform secret orthogonal matrix generation Q_u in O(d_b) derived from a
   hardware-bound 256-bit key + per-session nonce (supporting Crypto-Agility).
2. Concept-level / FCM-style quantization (INT2/INT3/INT4/INT6/INT8/FP16) with
   entropy coding (zlib bitstream) and temporal delta coding (SplitCom-style).
3. Optional privacy-preserving isotropic Gaussian perturbation (calibrated to
   thwart second-order Gram-matrix relational attacks while keeping O(d_b) geometry).
"""

from __future__ import annotations

import hashlib
import math
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def derive_seed(master_key: bytes, session_nonce: bytes) -> int:
    """Derive a deterministic 64-bit PRNG seed via SHA-256(key || nonce)."""
    digest = hashlib.sha256(master_key + b"||" + session_nonce).digest()
    return int.from_bytes(digest[:8], "little")


def sample_haar_orthogonal(
    d_b: int,
    master_key: bytes,
    session_nonce: bytes = b"session-0",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Sample a Haar-uniform random orthogonal matrix Q in O(d_b) via Mezzadri's QR method.
    Guarantees Q @ Q.T = I and Q.T @ Q = I to machine precision.
    """
    seed = derive_seed(master_key, session_nonce)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d_b, d_b), dtype=np.float64)
    q, r = np.linalg.qr(g)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[np.newaxis, :]
    return torch.tensor(q, device=device, dtype=dtype)


@dataclass
class BitstreamPacket:
    """Serialized compressed & encrypted concept-embedding packet."""
    payload: bytes
    shape: Tuple[int, ...]
    bits: int
    scale: np.ndarray
    zero_point: Optional[np.ndarray]
    raw_bytes: int
    compressed_bytes: int
    delta_coded: bool = False

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.compressed_bytes)


class OrthogonalLatentCryptoCodec:
    """
    Edge-resident CODECpilot crypto + compression stage.

    Operates on concept/latent tensors of shape [B, L, C, d_b] where:
      - C is the number of equivariant channels
      - d_b is the orthogonal fiber dimension (total dim d = C * d_b)
    """

    def __init__(
        self,
        channels: int,
        fiber_dim: int,
        master_key: bytes,
        session_nonce: bytes = b"s0",
        bits: int = 8,
        dp_sigma: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.master_key = master_key
        self.session_nonce = session_nonce
        self.bits = bits
        self.dp_sigma = dp_sigma
        self.device = torch.device(device)
        self.Q = sample_haar_orthogonal(
            fiber_dim, master_key, session_nonce, device=self.device, dtype=torch.float32
        )

    def rotate_session_key(self, new_nonce: bytes) -> None:
        """Crypto-agility: rotate ephemeral orthogonal basis per session."""
        self.session_nonce = new_nonce
        self.Q = sample_haar_orthogonal(
            self.fiber_dim, self.master_key, new_nonce, device=self.device, dtype=torch.float32
        )

    def encrypt_latent(self, z: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        """
        Encrypt plaintext latent z [..., C, d_b] -> z' = (z + eps) @ Q.
        Notice isotropic noise eps ~ N(0, sigma^2 I) is O(d_b)-invariant in distribution.
        """
        q = self.Q.to(device=z.device, dtype=z.dtype)
        if add_noise and self.dp_sigma > 0.0:
            z = z + torch.randn_like(z) * self.dp_sigma
        return torch.matmul(z, q)

    def decrypt_latent(self, z_enc: torch.Tensor) -> torch.Tensor:
        """Decrypt server-predicted encrypted latent z' -> z_hat = z' @ Q^T."""
        qt = self.Q.transpose(0, 1).to(device=z_enc.device, dtype=z_enc.dtype)
        return torch.matmul(z_enc, qt)

    @staticmethod
    def quantize_and_pack(
        tensor: torch.Tensor,
        bits: int = 8,
        prev_tensor: Optional[torch.Tensor] = None,
    ) -> BitstreamPacket:
        """
        FCM-style symmetric per-token/per-frame uniform quantization + optional
        temporal delta coding (SplitCom-style) + entropy coding (zlib).
        """
        t_cpu = tensor.detach().to(device="cpu", dtype=torch.float32)
        raw_bytes = t_cpu.numel() * 2  # Compare against FP16 baseline (2 bytes/elem)
        delta_coded = prev_tensor is not None
        target = t_cpu - prev_tensor.detach().cpu().float() if delta_coded else t_cpu

        if bits >= 16:
            arr = target.to(torch.float16).numpy()
            payload = zlib.compress(arr.tobytes(), level=6)
            return BitstreamPacket(
                payload=payload,
                shape=tuple(target.shape),
                bits=16,
                scale=np.ones((1,), dtype=np.float16),
                zero_point=None,
                raw_bytes=raw_bytes,
                compressed_bytes=len(payload) + 2,
                delta_coded=delta_coded,
            )

        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
        # Per-sample-token scale across last two dims (C, d_b)
        flat = target.reshape(-1, target.shape[-2] * target.shape[-1])
        max_abs = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / qmax).numpy().astype(np.float16)
        q_int = torch.clamp(torch.round(flat / torch.from_numpy(scale.astype(np.float32))), qmin, qmax)

        q_np = q_int.to(torch.int8).numpy()
        if bits <= 4:
            # Bit-pack two signed <=4-bit values into 1 byte (shifted to unsigned [0, 2^bits-1])
            offset = 1 << (bits - 1)
            u = (q_np.astype(np.int16) + offset).astype(np.uint8).ravel()
            if u.size % 2 == 1:
                u = np.concatenate([u, np.zeros(1, dtype=np.uint8)])
            packed = (u[0::2] << 4) | (u[1::2] & 0x0F)
            raw_stream = packed.tobytes()
        else:
            raw_stream = q_np.tobytes()

        payload = zlib.compress(raw_stream, level=6)
        meta_bytes = scale.nbytes + 16
        return BitstreamPacket(
            payload=payload,
            shape=tuple(target.shape),
            bits=bits,
            scale=scale,
            zero_point=None,
            raw_bytes=raw_bytes,
            compressed_bytes=len(payload) + meta_bytes,
            delta_coded=delta_coded,
        )

    @staticmethod
    def unpack_and_dequantize(
        packet: BitstreamPacket,
        prev_tensor: Optional[torch.Tensor] = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Inverse of quantize_and_pack."""
        raw_stream = zlib.decompress(packet.payload)
        numel = int(math.prod(packet.shape))
        if packet.bits >= 16:
            arr = np.frombuffer(raw_stream, dtype=np.float16).reshape(packet.shape)
            rec = torch.from_numpy(arr.copy()).float()
        else:
            if packet.bits <= 4:
                packed = np.frombuffer(raw_stream, dtype=np.uint8)
                hi = (packed >> 4) & 0x0F
                lo = packed & 0x0F
                u = np.empty(packed.size * 2, dtype=np.uint8)
                u[0::2] = hi
                u[1::2] = lo
                u = u[:numel]
                offset = 1 << (packet.bits - 1)
                q_np = u.astype(np.int16) - offset
            else:
                q_np = np.frombuffer(raw_stream, dtype=np.int8).astype(np.float32)
            flat = q_np.astype(np.float32).reshape(-1, packet.shape[-2] * packet.shape[-1])
            deq = flat * packet.scale.astype(np.float32)
            rec = torch.from_numpy(deq.reshape(packet.shape))

        if packet.delta_coded and prev_tensor is not None:
            rec = rec + prev_tensor.detach().cpu().float()
        return rec.to(device=device)

    def encode_and_stream(
        self, z: torch.Tensor, prev_z_enc: Optional[torch.Tensor] = None
    ) -> Tuple[BitstreamPacket, torch.Tensor]:
        """Encrypt -> Quantize -> Entropy-pack -> Return packet and reconstructed z_enc."""
        z_enc = self.encrypt_latent(z, add_noise=True)
        pkt = self.quantize_and_pack(z_enc, bits=self.bits, prev_tensor=prev_z_enc)
        z_enc_rec = self.unpack_and_dequantize(pkt, prev_tensor=prev_z_enc, device=z.device)
        return pkt, z_enc_rec


def verify_crypto_codec() -> Dict[str, float]:
    """Quick self-test verifying orthogonality and quantization round-trip."""
    codec = OrthogonalLatentCryptoCodec(channels=8, fiber_dim=32, master_key=b"test-key-01", bits=4)
    q = codec.Q
    orth_err = (q @ q.T - torch.eye(32)).abs().max().item()
    z = torch.randn(2, 16, 8, 32)
    pkt, z_enc_rec = codec.encode_and_stream(z)
    z_dec = codec.decrypt_latent(z_enc_rec)
    rel_mse = ((z - z_dec).pow(2).mean() / z.pow(2).mean()).item()
    return {
        "orthogonality_max_err": orth_err,
        "int4_compression_ratio_vs_fp16": pkt.compression_ratio,
        "int4_rel_mse": rel_mse,
    }


if __name__ == "__main__":
    print(verify_crypto_codec())

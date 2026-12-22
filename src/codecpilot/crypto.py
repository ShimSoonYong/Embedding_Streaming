"""Cryptographic primitives and TPM-style epoch key management for Embedding Streaming.

Provides a clean, fork-friendly public interface over:
  - Polar-Stiefel manifold projection (``stiefel_soft_whiten``)
  - Bilateral O(C) x O(d_b) and right-only O(d_b) orthogonal codecs
  - Per-concept symmetric wire quantization (``quantize_per_concept``)
  - ``SessionKeyManager`` enforcing automatic W-concept key rotation and
    explicit zeroization of superseded session keys (Algorithm 1 in the paper).
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Dict, Optional, Tuple

import torch

from codecpilot.bifego import BilateralCryptoCodec, stiefel_soft_whiten
from codecpilot.orthogonal import OrthogonalLatentCryptoCodec, sample_haar_orthogonal


def quantize_per_concept(tensor: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Symmetric per-concept quantization on the last two concept dimensions ``(..., C, d_b)``.

    Args:
        tensor: Concept tensor of shape ``(..., C, d_b)``.
        bits: Target bit-width (``2``, ``4``, or ``8``).

    Returns:
        Dequantized float tensor matching ``tensor.shape`` and ``tensor.dtype``.
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported wire bit-width: {bits}. Expected one of (2, 4, 8).")
    qmax = float((1 << (bits - 1)) - 1)
    scale = tensor.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6) / qmax
    q = torch.clamp(torch.round(tensor / scale), -qmax, qmax)
    return (q * scale).to(tensor.dtype)


def sample_per_patch_keys(
    n_patches: int,
    channels: int,
    fiber_dim: int,
    device: torch.device | str = "cpu",
    seed_base: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize independent Haar-uniform bilateral keys ``(L_p, R_p)`` per spatial patch.

    Uses vectorized Mezzadri QR sign correction so cross-patch Gram matrices cannot
    leak object silhouettes across multi-patch visual ciphertexts.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed_base))

    gl = torch.randn((n_patches, channels, channels), generator=gen)
    ql, rl = torch.linalg.qr(gl)
    dl = torch.sign(torch.diagonal(rl, dim1=-2, dim2=-1))
    dl[dl == 0] = 1.0
    L = (ql * dl.unsqueeze(-2)).to(device)

    gr = torch.randn((n_patches, fiber_dim, fiber_dim), generator=gen)
    qr, rr = torch.linalg.qr(gr)
    dr = torch.sign(torch.diagonal(rr, dim1=-2, dim2=-1))
    dr[dr == 0] = 1.0
    R = (qr * dr.unsqueeze(-2)).to(device)
    return L, R


class SessionKeyManager:
    """Client-side HKDF-SHA256 session key manager with W-concept forward secrecy.

    Models the client hardware-root key hierarchy (Section 4.2, Eqs. 1--2):
      1. Derives an ephemeral epoch seed ``sigma_{u,s} = HKDF(root_secret, client_id || epoch)``.
      2. Synthesizes Haar-uniform bilateral keys ``(L_u^{(s)}, R_u^{(s)})`` in ``O(C) x O(d_b)``.
      3. Automatically rotates keys every ``rotation_window`` concepts (default ``W=8``)
         and explicitly zeroizes superseded key matrices from memory.
    """

    def __init__(
        self,
        root_secret: bytes,
        client_id: str,
        channels: int = 32,
        fiber_dim: int = 16,
        rotation_window: int = 8,
        stiefel_alpha: float = 1.0,
        dp_sigma: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> None:
        if rotation_window < 1:
            raise ValueError("rotation_window must be >= 1")
        self._root_secret = root_secret
        self.client_id = client_id
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.rotation_window = rotation_window
        self.stiefel_alpha = stiefel_alpha
        self.dp_sigma = dp_sigma
        self.device = torch.device(device)

        self._active_epoch: Optional[int] = None
        self._active_codec: Optional[BilateralCryptoCodec] = None
        self._rotations: int = 0

    def _derive_epoch_seed(self, epoch: int) -> bytes:
        info = f"EmbeddingStreaming|{self.client_id}|epoch={epoch}".encode("utf-8")
        return hmac.new(self._root_secret, info, hashlib.sha256).digest()

    def _zeroize_active_codec(self) -> None:
        if self._active_codec is not None:
            with torch.no_grad():
                self._active_codec.L.zero_()
                self._active_codec.R.zero_()
            self._active_codec = None

    def epoch_for_step(self, concept_index: int) -> int:
        """Map a monotonically increasing concept index to its TPM rotation epoch."""
        return concept_index // self.rotation_window

    def get_codec(self, concept_index: int) -> BilateralCryptoCodec:
        """Return the active epoch's ``BilateralCryptoCodec``, rotating if needed."""
        epoch = self.epoch_for_step(concept_index)
        if self._active_epoch != epoch or self._active_codec is None:
            self._zeroize_active_codec()
            seed = self._derive_epoch_seed(epoch)
            self._active_codec = BilateralCryptoCodec(
                channels=self.channels,
                fiber_dim=self.fiber_dim,
                master_key=seed,
                session_nonce=f"ep-{epoch}".encode("utf-8"),
                stiefel_alpha=self.stiefel_alpha,
                dp_sigma=self.dp_sigma,
                device=self.device,
            )
            self._active_epoch = epoch
            self._rotations += 1
        return self._active_codec

    @property
    def active_epoch(self) -> Optional[int]:
        return self._active_epoch

    @property
    def rotation_count(self) -> int:
        return self._rotations

    def summary(self) -> Dict[str, object]:
        return {
            "client_id": self.client_id,
            "channels": self.channels,
            "fiber_dim": self.fiber_dim,
            "rotation_window": self.rotation_window,
            "active_epoch": self._active_epoch,
            "rotations_completed": self._rotations,
        }


__all__ = [
    "BilateralCryptoCodec",
    "OrthogonalLatentCryptoCodec",
    "SessionKeyManager",
    "quantize_per_concept",
    "sample_haar_orthogonal",
    "sample_per_patch_keys",
    "stiefel_soft_whiten",
]

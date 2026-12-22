"""Bilateral (O(C) x O(d_b))-equivariant JEPA predictors and Polar-Stiefel projection.

Implements client-side Polar-Stiefel projection, bilateral orthogonal encryption
(``BilateralCryptoCodec``), and zero-decryption bilaterally equivariant server
predictors (``BiFEGOJEPAPredictor`` and ``FastBiFEGOJEPAPredictor``).

For concept matrices ``Z_t`` in ``R^{C x d_b}`` and client orthogonal keys
``(L_u, R_u)`` in ``O(C) x O(d_b)``:
  - Polar projection maps ``Z_t`` onto the scaled Stiefel manifold
    ``sqrt(C) * St(d_b, C)`` so all ``d_b`` singular values equal ``sqrt(C)``.
  - Bilateral encryption computes ``U'_t = L_u U_t R_u + eps_t``.
  - Server layers compose bi-invariant Frobenius attention, Frobenius RMSNorm,
    and odd-order ternary operators ``A (B^T C)`` satisfying
    ``f(L_u U R_u) = L_u f(U) R_u`` without key disclosure.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from codecpilot.orthogonal import sample_haar_orthogonal


def stiefel_soft_whiten(z: torch.Tensor, alpha: float = 0.5, steps: int = 3) -> torch.Tensor:
    """Project concept matrices onto the scaled Stiefel manifold ``sqrt(C) * St(d_b, C)``.

    Given compact SVD ``Z_t = W_t Sigma_t V_t^T``, computes the polar factor
    ``U_t = sqrt(C) * W_t V_t^T`` when ``alpha >= 0.999`` (equalizing all ``d_b``
    singular values to ``sqrt(C)`` and fixing RMS norm to 1.0), or interpolates
    using ``steps`` iterations of Newton--Schulz orthogonalization for ``0 < alpha < 1``.
    """
    if alpha <= 0.0:
        return z
    if alpha >= 0.999:
        # Compute exact polar factor in float32 for numerical stability.
        orig_dtype = z.dtype
        w, _, vh = torch.linalg.svd(z.float(), full_matrices=False)
        u = torch.matmul(w, vh)
        u_scaled = u * math.sqrt(z.shape[-2])
        return u_scaled.to(orig_dtype)

    orig_rms = torch.sqrt(z.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-8))
    frob = torch.sqrt(z.pow(2).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-8))
    y = z / frob
    eye = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
    for _ in range(steps):
        yty = torch.matmul(y.transpose(-2, -1), y)
        y = 0.5 * torch.matmul(y, 3.0 * eye - yty)
    y_rms = torch.sqrt(y.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1e-8))
    y_scaled = y * (orig_rms / y_rms)
    return (1.0 - alpha) * z + alpha * y_scaled


class BilateralCryptoCodec:
    """Client-side Bilateral Orthogonal Encryption (L_u in O(C), R_u in O(d_b)) + Stiefel Whitening."""

    def __init__(
        self,
        channels: int,
        fiber_dim: int,
        master_key: bytes,
        session_nonce: bytes = b"bi-s0",
        stiefel_alpha: float = 0.0,
        dp_sigma: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.stiefel_alpha = stiefel_alpha
        self.dp_sigma = dp_sigma
        self.device = torch.device(device)
        self.L = sample_haar_orthogonal(channels, master_key + b":L", session_nonce, device=self.device)
        self.R = sample_haar_orthogonal(fiber_dim, master_key + b":R", session_nonce, device=self.device)

    def encrypt(self, z: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        z_w = stiefel_soft_whiten(z, alpha=self.stiefel_alpha)
        if add_noise and self.dp_sigma > 0.0:
            z_w = z_w + torch.randn_like(z_w) * self.dp_sigma
        Lm = self.L.to(device=z.device, dtype=z.dtype)
        Rm = self.R.to(device=z.device, dtype=z.dtype)
        # L @ Z @ R
        return torch.matmul(torch.matmul(Lm, z_w), Rm)

    def decrypt(self, z_enc: torch.Tensor) -> torch.Tensor:
        Lt = self.L.transpose(0, 1).to(device=z_enc.device, dtype=z_enc.dtype)
        Rt = self.R.transpose(0, 1).to(device=z_enc.device, dtype=z_enc.dtype)
        return torch.matmul(torch.matmul(Lt, z_enc), Rt)


class BiEquivariantRMSNorm(nn.Module):
    """Frobenius-norm RMSNorm equivariant under L_u in O(C) and R_u in O(d_b)."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, M, C, D] (M = number of bi-equivariant feature maps / slots)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=(-2, -1), keepdim=True) + self.eps)
        return x * inv_rms * self.gain


class BiEquivariantSlotLinear(nn.Module):
    """
    Linear mixing across invariant feature slots M_in -> M_out leaving (C, D) intact.
    Satisfies SlotLinear(L X R) == L SlotLinear(X) R for all L in O(C), R in O(D).
    """

    def __init__(self, m_in: int, m_out: int):
        super().__init__()
        self.linear = nn.Linear(m_in, m_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, M_in, C, D] -> permute M last -> F.linear -> permute back
        # Shape [B, L, C, D, M_in] -> [B, L, C, D, M_out] -> [B, L, M_out, C, D]
        return self.linear(x.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3).contiguous()


class BiEquivariantAttention(nn.Module):
    """
    (O(C) x O(D))-equivariant multi-head sequence attention via PyTorch SDPA.
    Flattens M_h slots x (C*D) into the SDPA head dimension so inner products
    satisfy tr((L Q R)^T (L K R)) = tr(Q^T K).
    """

    def __init__(self, num_slots: int, num_heads: int, channels: int, fiber_dim: int, dropout: float = 0.0):
        super().__init__()
        assert num_slots % num_heads == 0
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.m_head = num_slots // num_heads
        self.d_head = self.m_head * channels * fiber_dim
        self.dropout = dropout

        self.qkv = BiEquivariantSlotLinear(num_slots, num_slots * 3)
        self.out = BiEquivariantSlotLinear(num_slots, num_slots)
        slopes = [2.0 ** (-8.0 * (i + 1) / num_heads) for i in range(num_heads)]
        self.register_buffer("alibi_slopes", torch.tensor(slopes, dtype=torch.float32).view(1, num_heads, 1, 1))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # x: [B, L, M, C, D]
        B, L, M, C, D = x.shape
        H = self.num_heads
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=2)  # each [B, L, M, C, D]

        q = q.reshape(B, L, H, self.d_head).transpose(1, 2)
        k = k.reshape(B, L, H, self.d_head).transpose(1, 2)
        v = v.reshape(B, L, H, self.d_head).transpose(1, 2)

        pos = torch.arange(L, device=x.device)
        rel = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().to(x.dtype)
        bias = -self.alibi_slopes.to(x.dtype) * rel.view(1, 1, L, L)
        if causal:
            cmask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
            bias = bias.masked_fill(cmask.view(1, 1, L, L), float("-inf"))

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, L, M, C, D)
        return self.out(y)


class BiEquivariantTernaryFFN(nn.Module):
    """
    Nonlinear (O(C) x O(D))-equivariant FFN combining:
      1. Bi-invariant pairwise slot Frobenius Gram matrix S_{a,b} = <X_a, X_b>_F / sqrt(C*D).
      2. Odd-order ternary matrix multiplication T_k = (A_k @ B_k^T @ C_k) / sqrt(C*D),
         preserving (O(C) x O(D))-equivariance under nonlinear spectral transformations.
      3. MLP over S_{a,b} gating both direct slot projections and ternary branches.
    """

    def __init__(self, num_slots: int, channels: int, fiber_dim: int, ternary_slots: int = 4, mlp_hidden: int = 256):
        super().__init__()
        self.num_slots = num_slots
        self.scale_cd = math.sqrt(channels * fiber_dim)
        self.ternary_slots = ternary_slots

        self.proj_abc = BiEquivariantSlotLinear(num_slots, ternary_slots * 3)
        self.proj_v = BiEquivariantSlotLinear(num_slots, num_slots)
        self.down = BiEquivariantSlotLinear(num_slots + ternary_slots, num_slots)

        inv_dim = num_slots * num_slots
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, num_slots + ternary_slots),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, M, C, D]
        B, L, M, C, D = x.shape
        xf = x.reshape(B, L, M, C * D)
        # Bi-invariant M x M Frobenius Gram matrix
        S = torch.matmul(xf, xf.transpose(-2, -1)) / self.scale_cd  # [B, L, M, M]
        gates = self.gate_mlp(S.reshape(B, L, -1)).view(B, L, M + self.ternary_slots, 1, 1)

        # Odd-order ternary bilinear branch: A @ B^T @ C_m (O(C) x O(D)-equivariant).
        abc = self.proj_abc(x)
        A, Bm, Cm = abc.chunk(3, dim=2)  # each [B, L, K, C, D]
        # Stabilize ternary product with Frobenius norm scaling
        ab_t = torch.matmul(A, Bm.transpose(-2, -1)) / math.sqrt(D)  # [B, L, K, C, C]
        ternary = torch.matmul(ab_t, Cm) / math.sqrt(C)              # [B, L, K, C, D]
        # Bi-invariant soft norm clipping to bound cubic magnitude.
        t_norm = torch.sqrt(ternary.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)
        ternary = ternary / t_norm

        v = self.proj_v(x)
        cat = torch.cat([v, ternary], dim=2) * gates
        return self.down(cat)


class BiFEGOBlock(nn.Module):
    def __init__(self, num_slots: int, num_heads: int, channels: int, fiber_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = BiEquivariantRMSNorm()
        self.attn = BiEquivariantAttention(num_slots, num_heads, channels, fiber_dim, dropout=dropout)
        self.norm2 = BiEquivariantRMSNorm()
        self.ffn = BiEquivariantTernaryFFN(num_slots, channels, fiber_dim, ternary_slots=max(2, num_slots // 2))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal=causal)
        x = x + self.ffn(self.norm2(x))
        return x


class BiFEGOJEPAPredictor(nn.Module):
    """
    Bilateral (O(C) x O(d_b))-equivariant JEPA predictor.

    Lifts input Z' in [B, L, C, D] into multi-slot bi-equivariant representations via
    normalized odd-order spectral powers (Z', Z'(Z')^T Z', Z'((Z')^T Z')^2) and returns
    predicted encrypted latents Y' in [B, L, C, D] satisfying
    BiFEGO(L_u Z R_u) = L_u BiFEGO(Z) R_u.
    """

    def __init__(
        self,
        channels: int = 32,
        fiber_dim: int = 16,
        num_slots: int = 8,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.num_slots = num_slots
        # Lift 1 matrix Z' -> 3 odd-order basis slots [Z', Z'(Z')^T Z', Z'((Z')^T Z')^2] -> num_slots
        self.lift = BiEquivariantSlotLinear(3, num_slots)
        self.blocks = nn.ModuleList(
            [BiFEGOBlock(num_slots, num_heads, channels, fiber_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = BiEquivariantRMSNorm()
        self.out_proj = BiEquivariantSlotLinear(num_slots, 1)

    def forward(self, z_enc: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # z_enc: [B, L, C, D]
        z1 = z_enc
        g = torch.matmul(z1, z1.transpose(-2, -1)) / math.sqrt(self.fiber_dim)  # [B, L, C, C]
        z3 = torch.matmul(g, z1) / math.sqrt(self.channels)
        z3 = z3 / torch.sqrt(z3.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)
        z5 = torch.matmul(g, z3) / math.sqrt(self.channels)
        z5 = z5 / torch.sqrt(z5.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)

        h = torch.stack([z1, z3, z5], dim=2)  # [B, L, 3, C, D]
        h = self.lift(h)                       # [B, L, M, C, D]
        for blk in self.blocks:
            h = blk(h, causal=causal)
        out = self.out_proj(self.final_norm(h)).squeeze(2)  # [B, L, C, D]
        return out


@torch.no_grad()
def svd_spectrum_inversion_attack(
    intercepted: torch.Tensor,
    public_table: torch.Tensor,
    true_ids: torch.Tensor,
    topk: Tuple[int, ...] = (1, 10),
) -> Dict[str, float]:
    """
    Attack 7: Bilateral-invariant singular-value spectrum matching.
    Under Z' = L_u Z R_u, the singular-value vector sigma(Z') = sigma(Z) is invariant;
    matches normalized singular-value spectra against a closed public dictionary.
    """
    s_x = torch.linalg.svdvals(intercepted.float())   # [N, min(C, D)]
    s_r = torch.linalg.svdvals(public_table.float())  # [V, min(C, D)]
    s_x = F.normalize(s_x, dim=-1)
    s_r = F.normalize(s_r, dim=-1)
    sims = s_x @ s_r.T
    _, idx = torch.topk(sims, k=min(max(topk), s_r.shape[0]), dim=-1)
    true_ids = true_ids.reshape(-1, 1).to(idx.device)
    return {
        f"svd_spec_top{k}": (idx[:, : min(k, idx.shape[1])] == true_ids).any(dim=-1).float().mean().item()
        for k in topk
    }


class FastBiSlotLinear(nn.Module):
    """
    Zero-permute slot mixing via direct leading-axis batched GEMM on [B, L, M, C*D],
    avoiding 5D permute/contiguous memory copies per block.
    """

    def __init__(self, m_in: int, m_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(m_out, m_in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, M_in, CD] -> weight [M_out, M_in] @ x -> [B, L, M_out, CD]
        return torch.matmul(self.weight, x)


class FastBiRMSNorm(nn.Module):
    """Zero-reshape Frobenius RMSNorm on [B, L, M, CD]."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.gain


class FastBiAttention(nn.Module):
    """Zero-permute Bi-Equivariant SDPA Attention operating directly on [B, L, M, CD]."""

    def __init__(self, num_slots: int, num_heads: int, channels: int, fiber_dim: int, dropout: float = 0.0):
        super().__init__()
        assert num_slots % num_heads == 0
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.m_head = num_slots // num_heads
        self.d_head = self.m_head * channels * fiber_dim
        self.dropout = dropout
        self.qkv = FastBiSlotLinear(num_slots, num_slots * 3)
        self.out = FastBiSlotLinear(num_slots, num_slots)
        slopes = [2.0 ** (-8.0 * (i + 1) / num_heads) for i in range(num_heads)]
        self.register_buffer("alibi_slopes", torch.tensor(slopes, dtype=torch.float32).view(1, num_heads, 1, 1))

    def forward(self, x: torch.Tensor, causal: bool = True, alibi_bias: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, L, M, CD]
        B, L, M, CD = x.shape
        H = self.num_heads
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=2)
        q = q.reshape(B, L, H, self.d_head).transpose(1, 2)
        k = k.reshape(B, L, H, self.d_head).transpose(1, 2)
        v = v.reshape(B, L, H, self.d_head).transpose(1, 2)

        if alibi_bias is None:
            pos = torch.arange(L, device=x.device)
            rel = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().to(x.dtype)
            alibi_bias = -self.alibi_slopes.to(x.dtype) * rel.view(1, 1, L, L)
            if causal:
                cmask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
                alibi_bias = alibi_bias.masked_fill(cmask.view(1, 1, L, L), float("-inf"))

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=alibi_bias, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, L, M, CD)
        return self.out(y)


class FastBiTernaryFFN(nn.Module):
    """
    Associative bi-equivariant ternary FFN.
    Uses right-associated A @ (B^T @ C) when C >= D to form D x D intermediates
    rather than C x C while preserving identical bilateral equivariance, together
    with fused zero-permute FastBiSlotLinear projections.
    """

    def __init__(self, num_slots: int, channels: int, fiber_dim: int, ternary_slots: int = 4, mlp_hidden: int = 256):
        super().__init__()
        self.num_slots = num_slots
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.scale_cd = math.sqrt(channels * fiber_dim)
        self.inv_sqrt_c = 1.0 / math.sqrt(channels)
        self.inv_sqrt_d = 1.0 / math.sqrt(fiber_dim)
        self.ternary_slots = ternary_slots

        # Fuse proj_v and proj_abc into a single GEMM: M -> M + 3*K.
        self.proj_vabc = FastBiSlotLinear(num_slots, num_slots + ternary_slots * 3)
        self.down = FastBiSlotLinear(num_slots + ternary_slots, num_slots)

        inv_dim = num_slots * num_slots
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, num_slots + ternary_slots),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, M, CD]
        B, L, M, CD = x.shape
        C, D, K = self.channels, self.fiber_dim, self.ternary_slots

        # Bi-invariant M x M Frobenius Gram matrix
        S = torch.matmul(x, x.transpose(-2, -1)) * (1.0 / self.scale_cd)  # [B, L, M, M]
        gates = self.gate_mlp(S.reshape(B, L, M * M)).unsqueeze(-1)       # [B, L, M+K, 1]

        vabc = self.proj_vabc(x)  # [B, L, M + 3K, CD]
        v = vabc[:, :, :M, :]
        abc = vabc[:, :, M:, :].view(B, L, 3, K, C, D)
        A, Bm, Cm = abc[:, :, 0], abc[:, :, 1], abc[:, :, 2]

        # Associative factoring: A @ (B^T @ C) -> [B, L, K, D, D] when C >= D.
        if C >= D:
            bt_c = torch.matmul(Bm.transpose(-2, -1), Cm) * self.inv_sqrt_c  # [B, L, K, D, D]
            ternary = torch.matmul(A, bt_c) * self.inv_sqrt_d                # [B, L, K, C, D]
        else:
            ab_t = torch.matmul(A, Bm.transpose(-2, -1)) * self.inv_sqrt_d
            ternary = torch.matmul(ab_t, Cm) * self.inv_sqrt_c

        ternary = ternary.reshape(B, L, K, CD)
        t_norm = torch.sqrt(ternary.pow(2).mean(dim=-1, keepdim=True) + 1.0)
        ternary = ternary / t_norm

        cat = torch.cat([v, ternary], dim=2) * gates
        return self.down(cat)


class FastBiFEGOBlock(nn.Module):
    def __init__(
        self,
        num_slots: int,
        num_heads: int,
        channels: int,
        fiber_dim: int,
        ternary_slots: int | None = None,
        mlp_hidden: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = FastBiRMSNorm()
        self.attn = FastBiAttention(num_slots, num_heads, channels, fiber_dim, dropout=dropout)
        self.norm2 = FastBiRMSNorm()
        t_slots = ternary_slots if ternary_slots is not None else max(2, num_slots // 2)
        self.ffn = FastBiTernaryFFN(num_slots, channels, fiber_dim, ternary_slots=t_slots, mlp_hidden=mlp_hidden)

    def forward(self, x: torch.Tensor, causal: bool = True, alibi_bias: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal=causal, alibi_bias=alibi_bias)
        x = x + self.ffn(self.norm2(x))
        return x


class FastBiFEGOJEPAPredictor(nn.Module):
    """
    Hardware-aligned Fast-BiFEGO-JEPA predictor:
      - Zero-permute batched GEMM slot mixing on [B, L, M, C*D].
      - Associative right-factored ternary operators A @ (B^T @ C).
      - Right-Gram D x D odd-order spectral lift Z (Z^T Z) when C >= D.
      - Shared per-forward ALiBi bias across all layers.
      - Compatible with BF16 autocast while preserving (O(C) x O(D)) equivariance.
    """

    def __init__(
        self,
        channels: int = 32,
        fiber_dim: int = 16,
        num_slots: int = 8,
        num_layers: int = 4,
        num_heads: int = 4,
        ternary_slots: int | None = None,
        mlp_hidden: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.lift = FastBiSlotLinear(3, num_slots)
        self.blocks = nn.ModuleList(
            [
                FastBiFEGOBlock(
                    num_slots,
                    num_heads,
                    channels,
                    fiber_dim,
                    ternary_slots=ternary_slots,
                    mlp_hidden=mlp_hidden,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = FastBiRMSNorm()
        self.out_proj = FastBiSlotLinear(num_slots, 1)
        slopes = [2.0 ** (-8.0 * (i + 1) / num_heads) for i in range(num_heads)]
        self.register_buffer("alibi_slopes", torch.tensor(slopes, dtype=torch.float32).view(1, num_heads, 1, 1))

    def forward(self, z_enc: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # z_enc: [B, L, C, D]
        B, L, C, D = z_enc.shape
        CD = C * D
        # Associative D x D right-Gram spectral lift when C >= D.
        if C >= D:
            gr = torch.matmul(z_enc.transpose(-2, -1), z_enc) / math.sqrt(C)  # [B, L, D, D]
            z3 = torch.matmul(z_enc, gr) / math.sqrt(D)
            z3 = z3 / torch.sqrt(z3.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)
            z5 = torch.matmul(z3, gr) / math.sqrt(D)
            z5 = z5 / torch.sqrt(z5.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)
        else:
            gl = torch.matmul(z_enc, z_enc.transpose(-2, -1)) / math.sqrt(D)
            z3 = torch.matmul(gl, z_enc) / math.sqrt(C)
            z3 = z3 / torch.sqrt(z3.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)
            z5 = torch.matmul(gl, z3) / math.sqrt(C)
            z5 = z5 / torch.sqrt(z5.pow(2).mean(dim=(-2, -1), keepdim=True) + 1.0)

        h = torch.stack([z_enc.reshape(B, L, CD), z3.reshape(B, L, CD), z5.reshape(B, L, CD)], dim=2)
        h = self.lift(h)  # [B, L, M, CD]

        # Build ALiBi + causal bias ONCE and share across all layers
        pos = torch.arange(L, device=z_enc.device)
        rel = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().to(h.dtype)
        alibi_bias = -self.alibi_slopes.to(h.dtype) * rel.view(1, 1, L, L)
        if causal:
            cmask = torch.triu(torch.ones(L, L, device=z_enc.device, dtype=torch.bool), diagonal=1)
            alibi_bias = alibi_bias.masked_fill(cmask.view(1, 1, L, L), float("-inf"))

        for blk in self.blocks:
            h = blk(h, causal=causal, alibi_bias=alibi_bias)
        out = self.out_proj(self.final_norm(h)).reshape(B, L, C, D)
        return out


def verify_bilateral_equivariance(device: str = "cuda", fast: bool = False) -> Dict[str, float]:
    """Prove exact (O(C) x O(d_b)) bilateral equivariance & gradient invariance across distinct (L_b, R_b)."""
    torch.manual_seed(42)
    B, L, C, D = 4, 10, 32, 16
    cls = FastBiFEGOJEPAPredictor if fast else BiFEGOJEPAPredictor
    model = cls(channels=C, fiber_dim=D, num_slots=8, num_layers=3, num_heads=4).to(device).eval()

    z = torch.randn(B, L, C, D, device=device)
    y = torch.randn(B, L, C, D, device=device)
    Ls = torch.stack([sample_haar_orthogonal(C, f"bi-L-{b}".encode(), b"s0", device=device) for b in range(B)])
    Rs = torch.stack([sample_haar_orthogonal(D, f"bi-R-{b}".encode(), b"s0", device=device) for b in range(B)])

    z_enc = torch.einsum("bic,blcd,bdj->blij", Ls, z, Rs)
    y_enc = torch.einsum("bic,blcd,bdj->blij", Ls, y, Rs)

    out_p = model(z)
    out_e = model(z_enc)
    out_p_rot = torch.einsum("bic,blcd,bdj->blij", Ls, out_p, Rs)

    fwd_max_err = (out_e - out_p_rot).abs().max().item()
    fwd_rel_err = ((out_e - out_p_rot).norm() / out_p_rot.norm().clamp(min=1e-8)).item()

    # Gradient invariance check
    model.zero_grad()
    lp = F.mse_loss(model(z), y)
    lp.backward()
    gp = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad()
    le = F.mse_loss(model(z_enc), y_enc)
    le.backward()
    ge = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    grad_max_err = max((a - b).abs().max().item() for a, b in zip(gp, ge))

    # Also test BF16 equivariance if CUDA
    bf16_rel_err = 0.0
    if device == "cuda" and fast:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            op_bf = model(z)
            oe_bf = model(z_enc)
            op_rot_bf = torch.einsum("bic,blcd,bdj->blij", Ls.to(op_bf.dtype), op_bf, Rs.to(op_bf.dtype))
            bf16_rel_err = ((oe_bf - op_rot_bf).float().norm() / op_rot_bf.float().norm().clamp(min=1e-8)).item()

    return {
        "bilateral_fwd_max_err": fwd_max_err,
        "bilateral_fwd_rel_err": fwd_rel_err,
        "bilateral_grad_inv_max_err": grad_max_err,
        "bilateral_bf16_rel_err": bf16_rel_err,
        "params": sum(p.numel() for p in model.parameters()),
    }


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("BiFEGO-JEPA Bilateral Equivariance Proof on", dev)
    print("Original:", verify_bilateral_equivariance(dev, fast=False))
    print("FastBiFEGO:", verify_bilateral_equivariance(dev, fast=True))

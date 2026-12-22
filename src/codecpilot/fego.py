"""Over-spanning O(d_b)-equivariant JEPA predictor (FEGO-JEPA).

Implements an O(d_b)-equivariant sequence transformer over concept matrices
``Z in R^{B x L x C x d_b}`` using over-spanning channel-fiber geometry
(``C >= 2 * d_b``), cuBLAS channel linear projections, fiber-norm RMSNorm,
ALiBi-biased SDPA self-attention, and a reduced Gram-operator FFN.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastEquivariantRMSNorm(nn.Module):
    """Fiber-norm RMSNorm with channel scalar weights; strictly O(d_b)-equivariant."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, 1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C, D]
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv_rms) * self.weight


class FastChannelLinear(nn.Module):
    """Channel projection acting along axis C of ``[B, L, C, D]`` via ``F.linear``."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.linear = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C_in, D] -> [B, L, C_out, D]
        return self.linear(x.transpose(-2, -1)).transpose(-2, -1)


def _alibi_slopes(num_heads: int) -> torch.Tensor:
    def get_slopes_power_of_2(n: int):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start * (start**i) for i in range(n)]

    if math.log2(num_heads).is_integer():
        slopes = get_slopes_power_of_2(num_heads)
    else:
        closest = 2 ** math.floor(math.log2(num_heads))
        slopes = get_slopes_power_of_2(closest) + get_slopes_power_of_2(2 * closest)[0::2][: num_heads - closest]
    return torch.tensor(slopes, dtype=torch.float32)


class FastEquivariantSDPA(nn.Module):
    """O(d_b)-equivariant multi-head self-attention implemented with PyTorch SDPA.

    Flattening ``(C_h, d_b)`` into the SDPA head dimension computes inner products
    ``sum_c <Q_{i,c,:} R_u, K_{j,c,:} R_u> = sum_c <Q_{i,c,:}, K_{j,c,:}>``, which
    are invariant to orthogonal rotations ``R_u in O(d_b)``.
    """

    def __init__(self, channels: int, num_heads: int, fiber_dim: int, dropout: float = 0.0):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.c_head = channels // num_heads
        self.fiber_dim = fiber_dim
        self.d_head = self.c_head * fiber_dim
        self.dropout = dropout

        # Fused QKV projection along channel axis C -> 3*C in a single cuBLAS GEMM.
        self.qkv_proj = nn.Linear(channels, channels * 3, bias=False)
        self.o_proj = nn.Linear(channels, channels, bias=False)
        self.register_buffer("alibi_slopes", _alibi_slopes(num_heads).view(1, num_heads, 1, 1))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # x: [B, L, C, D]
        B, L, C, D = x.shape
        H, Ch = self.num_heads, self.c_head

        # Single fused cuBLAS GEMM over C
        qkv = self.qkv_proj(x.transpose(-2, -1)).transpose(-2, -1)  # [B, L, 3C, D]
        q, k, v = qkv.chunk(3, dim=-2)

        # Reshape [B, L, H, Ch*D] -> [B, H, L, d_head] for native SDPA
        q = q.reshape(B, L, H, self.d_head).transpose(1, 2)
        k = k.reshape(B, L, H, self.d_head).transpose(1, 2)
        v = v.reshape(B, L, H, self.d_head).transpose(1, 2)

        # Construct ALiBi + optional causal additive bias (strictly O(d_b)-invariant)
        pos = torch.arange(L, device=x.device)
        rel_dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().to(x.dtype)
        attn_bias = -self.alibi_slopes.to(x.dtype) * rel_dist.view(1, 1, L, L)
        if causal:
            cmask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
            attn_bias = attn_bias.masked_fill(cmask.view(1, 1, L, L), float("-inf"))

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.dropout if self.training else 0.0
        )  # [B, H, L, Ch*D]

        out = out.transpose(1, 2).reshape(B, L, C, D)
        return self.o_proj(out.transpose(-2, -1)).transpose(-2, -1)


class EquivariantGramOperatorFFN(nn.Module):
    """
    Full-rank O(d_b)-equivariant feed-forward network (FEGO-FFN).

    Computes an O(d_b)-invariant reduced Channel-Gram descriptor
    ``G_l = (U_l @ V_l^T) / sqrt(d_b)`` in ``R^{r x r}`` and passes flattened ``G_l``
    through an MLP to synthesize:
      (1) channel-wise nonlinear gates ``g_l`` in ``R^{2C}``, and
      (2) low-rank cross-channel mixing factors ``A_l in R^{C x m}``, ``B_l in R^{m x C}``.
    When ``C >= d_b``, the resulting operator ``Down(g_l * W_v(X)) + A_l (B_l X)``
    spans ``R^{C x d_b}`` while preserving O(d_b)-equivariance via batched cuBLAS GEMMs.
    """

    def __init__(
        self,
        channels: int,
        fiber_dim: int,
        gram_rank: int = 16,
        mix_rank: int = 16,
        mlp_hidden: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.gram_rank = min(gram_rank, channels)
        self.mix_rank = mix_rank

        # Project C -> gram_rank for fast O(d_b)-invariant Gram summary
        self.u_gram = nn.Linear(channels, self.gram_rank, bias=False)
        self.v_gram = nn.Linear(channels, self.gram_rank, bias=False)

        # Standard high-capacity MLP on invariant scalars (r^2 Gram entries + C fiber norms)
        inv_dim = self.gram_rank * self.gram_rank + channels
        self.hyper_mlp = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, mlp_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.SiLU(),
        )
        # Synthesize low-rank equivariant channel operator M = A @ B (shape C x m and m x C)
        self.to_A = nn.Linear(mlp_hidden, channels * mix_rank)
        self.to_B = nn.Linear(mlp_hidden, mix_rank * channels)
        # Initialize small for stable residual start
        nn.init.normal_(self.to_A.weight, std=0.02)
        nn.init.zeros_(self.to_A.bias)
        nn.init.normal_(self.to_B.weight, std=0.02)
        nn.init.zeros_(self.to_B.bias)

        # Plus fast gated channel projection
        self.val_proj = nn.Linear(channels, channels * 2, bias=False)
        self.to_gate = nn.Linear(mlp_hidden, channels * 2)
        self.out_proj = nn.Linear(channels * 2, channels, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C, D]
        B, L, C, D = x.shape
        xt = x.transpose(-2, -1)  # [B, L, D, C]

        # 1) Compute strictly O(d_b)-invariant Gram descriptor G = U @ V^T / sqrt(D)
        u = self.u_gram(xt).transpose(-2, -1)  # [B, L, r, D]
        v = self.v_gram(xt).transpose(-2, -1)  # [B, L, r, D]
        gram = torch.matmul(u, v.transpose(-2, -1)) / math.sqrt(D)  # [B, L, r, r]
        norms = torch.sqrt(x.pow(2).mean(dim=-1) + 1e-6)             # [B, L, C]
        inv_feat = torch.cat([gram.reshape(B, L, -1), norms], dim=-1)

        # 2) High-capacity nonlinear reasoning purely in invariant scalar space
        h_inv = self.hyper_mlp(inv_feat)  # [B, L, mlp_hidden]

        # 3) Apply synthesized low-rank equivariant channel operator (A @ (B @ X))
        A = self.to_A(h_inv).view(B, L, C, self.mix_rank)
        Bm = self.to_B(h_inv).view(B, L, self.mix_rank, C)
        # B @ X: [B, L, m, C] @ [B, L, C, D] -> [B, L, m, D]; A @ (B @ X) -> [B, L, C, D]
        op_out = torch.matmul(A, torch.matmul(Bm, x)) / math.sqrt(self.mix_rank)

        # 4) Plus fast gated channel FFN
        gate = F.silu(self.to_gate(h_inv)).unsqueeze(-1)  # [B, L, 2C, 1]
        val = self.val_proj(xt).transpose(-2, -1)         # [B, L, 2C, D]
        gated_out = self.out_proj((gate * val).transpose(-2, -1)).transpose(-2, -1)

        return self.dropout(op_out + gated_out)


class FEGOJEPABlock(nn.Module):
    """Pre-norm Fast Full-Rank Equivariant Gram-Operator JEPA Block."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        fiber_dim: int,
        gram_rank: int = 16,
        mix_rank: int = 16,
        mlp_hidden: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = FastEquivariantRMSNorm(channels)
        self.attn = FastEquivariantSDPA(channels, num_heads, fiber_dim, dropout=dropout)
        self.norm2 = FastEquivariantRMSNorm(channels)
        self.ffn = EquivariantGramOperatorFFN(
            channels, fiber_dim, gram_rank=gram_rank, mix_rank=mix_rank, mlp_hidden=mlp_hidden, dropout=dropout
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal=causal)
        x = x + self.ffn(self.norm2(x))
        return x


class FEGOJEPAPredictor(nn.Module):
    """
    Full-rank O(d_b)-equivariant JEPA predictor (FEGO-JEPA).

    Default geometry: channels=32, fiber_dim=16 (d_model=512, C = 2*d_b)
    or channels=64, fiber_dim=16 (d_model=1024, C = 4*d_b).
    """

    def __init__(
        self,
        channels: int = 32,
        fiber_dim: int = 16,
        num_layers: int = 6,
        num_heads: int = 8,
        gram_rank: int = 16,
        mix_rank: int = 16,
        mlp_hidden: int = 512,
        dropout: float = 0.0,
        allow_rank_deficient: bool = False,
    ):
        super().__init__()
        if not allow_rank_deficient:
            assert channels >= fiber_dim, (
                f"Full-rank equivariant expressivity requires channels ({channels}) >= fiber_dim ({fiber_dim})"
            )
        self.channels = channels
        self.fiber_dim = fiber_dim
        self.d_model = channels * fiber_dim

        self.in_proj = FastChannelLinear(channels, channels)
        self.blocks = nn.ModuleList(
            [
                FEGOJEPABlock(
                    channels=channels,
                    num_heads=num_heads,
                    fiber_dim=fiber_dim,
                    gram_rank=gram_rank,
                    mix_rank=mix_rank,
                    mlp_hidden=mlp_hidden,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = FastEquivariantRMSNorm(channels)
        self.out_proj = FastChannelLinear(channels, channels)

    def forward(self, z_enc: torch.Tensor, causal: bool = True) -> torch.Tensor:
        h = self.in_proj(z_enc)
        for blk in self.blocks:
            h = blk(h, causal=causal)
        return self.out_proj(self.final_norm(h))

    @staticmethod
    def jepa_loss(
        pred_enc: torch.Tensor,
        target_enc: torch.Tensor,
        var_reg: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        mse = F.mse_loss(pred_enc, target_enc)
        p_flat = pred_enc.flatten(start_dim=-2)
        t_flat = target_enc.flatten(start_dim=-2)
        cos = F.cosine_similarity(p_flat, t_flat, dim=-1).mean()
        cos_loss = 1.0 - cos
        norms = torch.sqrt(pred_enc.pow(2).mean(dim=-1) + 1e-6)
        std_norms = torch.sqrt(norms.var(dim=(0, 1)) + 1e-4)
        anti_collapse = F.relu(0.5 - std_norms).mean()
        loss = mse + 0.5 * cos_loss + var_reg * anti_collapse
        return loss, {
            "loss": loss.item(),
            "mse": mse.item(),
            "cos_sim": cos.item(),
            "anti_collapse": anti_collapse.item(),
        }


def verify_fego_equivariance_and_speed(device: str = "cuda") -> Dict[str, float]:
    """Verify exact equivariance, gradient invariance, and cuBLAS/SDPA speed vs. Std Transformer."""
    from codecpilot.orthogonal import sample_haar_orthogonal

    torch.manual_seed(42)
    B, L, C, D = 8, 16, 32, 16
    model = FEGOJEPAPredictor(channels=C, fiber_dim=D, num_layers=6, num_heads=8, mlp_hidden=768).to(device).eval()

    z = torch.randn(B, L, C, D, device=device)
    y = torch.randn(B, L, C, D, device=device)
    qs = torch.stack(
        [sample_haar_orthogonal(D, f"fego-u-{b}".encode(), b"s0", device=device) for b in range(B)], dim=0
    )
    z_enc = torch.einsum("blcd,bde->blce", z, qs)
    y_enc = torch.einsum("blcd,bde->blce", y, qs)

    out_plain = model(z)
    out_enc = model(z_enc)
    out_plain_rot = torch.einsum("blcd,bde->blce", out_plain, qs)
    fwd_max_err = (out_enc - out_plain_rot).abs().max().item()
    fwd_rel_err = ((out_enc - out_plain_rot).norm() / out_plain_rot.norm().clamp(min=1e-8)).item()

    # Gradient invariance
    model.zero_grad()
    lp, _ = model.jepa_loss(model(z), y)
    lp.backward()
    gp = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad()
    le, _ = model.jepa_loss(model(z_enc), y_enc)
    le.backward()
    ge = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    grad_max_err = max((a - b).abs().max().item() for a, b in zip(gp, ge))

    # Speed benchmark vs matched-param Standard Transformer on same L=16, B=64
    std_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048, batch_first=True, norm_first=True)
    std_tf = nn.TransformerEncoder(std_layer, num_layers=6).to(device).eval()
    fego_params = sum(p.numel() for p in model.parameters())
    std_params = sum(p.numel() for p in std_tf.parameters())

    with torch.no_grad():
        zb = torch.randn(64, L, C, D, device=device)
        xb = torch.randn(64, L, C * D, device=device)
        for _ in range(5):
            _ = model(zb)
            _ = std_tf(xb)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            _ = model(zb)
        if device == "cuda":
            torch.cuda.synchronize()
        fego_ms = (time.perf_counter() - t0) * 1000.0 / 30

        t0 = time.perf_counter()
        for _ in range(30):
            _ = std_tf(xb)
        if device == "cuda":
            torch.cuda.synchronize()
        std_ms = (time.perf_counter() - t0) * 1000.0 / 30

    return {
        "fego_params": fego_params,
        "std_params": std_params,
        "forward_equivariance_max_err": fwd_max_err,
        "forward_equivariance_rel_err": fwd_rel_err,
        "gradient_invariance_max_err": grad_max_err,
        "fego_b64_l16_ms": round(fego_ms, 3),
        "std_b64_l16_ms": round(std_ms, 3),
        "single_step_overhead_x": round(fego_ms / max(1e-6, std_ms), 2),
    }


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(verify_fego_equivariance_and_speed(dev))

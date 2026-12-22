"""
Comprehensive Cryptanalysis & Embedding Inversion Attack Suite for CODECpilot.

Implements 5 realistic honest-but-curious cloud server adversaries:
1. Direct Cosine Nearest-Neighbor Inversion Attack (Cosine EIA):
   Matches intercepted embeddings against a known public embedding table.
2. Element-Wise Differential Nearest Neighbor (EDNN, EMNLP):
   Exploits pairwise coordinate differences to defeat glide-reflections/shifts.
3. Permutation-Breaking / Spectral Sorting Attack (inspired by Hidden No More, arXiv:2505.18332):
   Attempts to invert dimension permutations using marginal statistics / variance ordering.
4. Learned Neural Inversion Decoder (Supervised Shadow-Model Attack):
   Adversary trains an MLP decoder on plaintext (embedding -> token/class) and evaluates
   recovery on intercepted encrypted embeddings (with and without adaptive retraining).
5. Second-Order Gram-Matrix Relational Matching Attack (Orthogonal-Specific Cryptanalysis!):
   CRITICAL: Orthogonal transforms preserve inner products <z_i Q, z_j Q> == <z_i, z_j>.
   This strong adversary computes the N x N Gram matrix G_enc = Z_enc Z_enc^T and tries
   to align it with a public reference Gram matrix G_pub via spectral/Sinkhorn matching!
   We evaluate how (a) Session Key Rotation, (b) Concept-Chunking, and (c) Isotropic
   Gaussian DP Noise (sigma) degrade even this strongest second-order attack!
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def flatten_concepts(z: torch.Tensor) -> torch.Tensor:
    """Flatten [..., C, d_b] -> [N, C*d_b]."""
    return z.reshape(-1, z.shape[-2] * z.shape[-1])


@torch.no_grad()
def cosine_nn_inversion_attack(
    intercepted: torch.Tensor,
    public_table: torch.Tensor,
    true_ids: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """Attack 1: Direct Cosine Nearest-Neighbor lookup against public embedding dictionary."""
    q = F.normalize(flatten_concepts(intercepted).float(), dim=-1)
    ref = F.normalize(flatten_concepts(public_table).float(), dim=-1)
    sims = q @ ref.T  # [N, V]
    max_k = max(topk)
    _, indices = torch.topk(sims, k=min(max_k, ref.shape[0]), dim=-1)
    true_ids = true_ids.reshape(-1, 1).to(indices.device)
    res = {}
    for k in topk:
        kk = min(k, indices.shape[1])
        hit = (indices[:, :kk] == true_ids).any(dim=-1).float().mean().item()
        res[f"cosine_eia_top{k}"] = hit
    return res


@torch.no_grad()
def ednn_inversion_attack(
    intercepted: torch.Tensor,
    public_table: torch.Tensor,
    true_ids: torch.Tensor,
    topk: Tuple[int, ...] = (1, 10),
) -> Dict[str, float]:
    """
    Attack 2: Element-wise Differential Nearest Neighbor (EDNN).
    Matches sorted coordinate distribution & adjacent coordinate differentials, which
    breaks naive additive/scaling/glide-reflection obfuscation.
    """
    x = flatten_concepts(intercepted).float()
    ref = flatten_concepts(public_table).float()
    # Sort coordinates descending (permutation-invariant fingerprint!)
    x_sorted, _ = torch.sort(x, dim=-1, descending=True)
    r_sorted, _ = torch.sort(ref, dim=-1, descending=True)
    # Differential features
    x_diff = x_sorted[:, :-1] - x_sorted[:, 1:]
    r_diff = r_sorted[:, :-1] - r_sorted[:, 1:]
    x_f = F.normalize(x_diff, dim=-1)
    r_f = F.normalize(r_diff, dim=-1)
    sims = x_f @ r_f.T
    _, indices = torch.topk(sims, k=min(max(topk), ref.shape[0]), dim=-1)
    true_ids = true_ids.reshape(-1, 1).to(indices.device)
    return {
        f"ednn_top{k}": (indices[:, : min(k, indices.shape[1])] == true_ids).any(dim=-1).float().mean().item()
        for k in topk
    }


@torch.no_grad()
def permutation_unscramble_attack(
    intercepted: torch.Tensor,
    public_samples: torch.Tensor,
    public_table: torch.Tensor,
    true_ids: torch.Tensor,
) -> Dict[str, float]:
    """
    Attack 3: Permutation-Breaking Attack (Hidden No More style).
    Aligns intercepted feature dimensions to plaintext feature dimensions by matching
    per-dimension variance/mean/kurtosis rank orders, then performs Cosine NN lookup.
    Breaks naive permutation encryption with high accuracy, but fails on dense O(d_b) rotation!
    """
    x = flatten_concepts(intercepted).float()
    pub = flatten_concepts(public_samples).float()
    # Rank dimensions by empirical standard deviation
    x_order = torch.argsort(x.std(dim=0))
    p_order = torch.argsort(pub.std(dim=0))
    # Map intercepted dims back to estimated plaintext dims
    inv_map = torch.empty_like(x_order)
    inv_map[p_order] = x_order
    x_unscrambled = x[:, inv_map]

    q = F.normalize(x_unscrambled, dim=-1)
    ref = F.normalize(flatten_concepts(public_table).float(), dim=-1)
    sims = q @ ref.T
    _, idx = torch.topk(sims, k=min(10, ref.shape[0]), dim=-1)
    true_ids = true_ids.reshape(-1, 1).to(idx.device)
    return {
        "perm_break_top1": (idx[:, :1] == true_ids).any(dim=-1).float().mean().item(),
        "perm_break_top10": (idx[:, :10] == true_ids).any(dim=-1).float().mean().item(),
    }


def learned_mlp_inversion_attack(
    train_plain_emb: torch.Tensor,
    train_labels: torch.Tensor,
    test_intercepted_emb: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    epochs: int = 40,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Attack 4: Shadow-Model MLP Inversion Decoder.
    Adversary trains a strong MLP classifier on public plaintext embeddings and applies
    it to intercepted client embeddings.
    """
    with torch.enable_grad():
        x_tr = flatten_concepts(train_plain_emb).detach().float().to(device)
        y_tr = train_labels.detach().reshape(-1).long().to(device)
        x_te = flatten_concepts(test_intercepted_emb).detach().float().to(device)
        y_te = test_labels.detach().reshape(-1).long().to(device)

        d_in = x_tr.shape[-1]
        mlp = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, num_classes),
        ).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)

        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(mlp(x_tr), y_tr)
            loss.backward()
            opt.step()

    with torch.no_grad():
        logits = mlp(x_te)
        top1 = (logits.argmax(dim=-1) == y_te).float().mean().item()
        k = min(5, num_classes)
        top5 = (torch.topk(logits, k=k, dim=-1).indices == y_te.unsqueeze(-1)).any(dim=-1).float().mean().item()
    return {"mlp_inversion_top1": top1, "mlp_inversion_top5": top5}


@torch.no_grad()
def gram_matrix_relational_attack(
    intercepted: torch.Tensor,
    public_reference: torch.Tensor,
    true_perm: torch.Tensor,
    max_n: int = 128,
) -> Dict[str, float]:
    """
    Attack 5 (Strongest Orthogonal Cryptanalysis): Gram-Matrix Spectral & Degree Alignment.

    Because Q_u in O(d_b) preserves inner products (<z_i Q_u, z_j Q_u> == <z_i, z_j>),
    an adversary who observes a large batch of N embeddings from a SINGLE session using
    a FIXED key Q_u AND possesses an identical/closely matched public corpus can compute:
      G_enc = X_enc X_enc^T   vs.   G_pub = X_pub X_pub^T
    and solve a Graph Matching / Quadratic Assignment proxy (sorted row-signature + spectral
    embedding Hungarian matching) to recover sample identities!

    Note:
      - Under exact noiseless same-corpus conditions (worst-case oracle!), Gram matching
        can recover a nontrivial fraction of items!
      - Under realistic corpus mismatch + Concept-Chunking + small isotropic DP noise sigma
        + per-session key rotation, Gram-matrix matching collapses sharply.
    """
    x_enc = flatten_concepts(intercepted).float().cpu()[:max_n]
    x_pub = flatten_concepts(public_reference).float().cpu()[:max_n]
    n = min(x_enc.shape[0], x_pub.shape[0])
    x_enc, x_pub = x_enc[:n], x_pub[:n]
    t_perm = true_perm[:n].cpu().numpy()

    # Normalized Gram matrices
    g_enc = (F.normalize(x_enc, dim=-1) @ F.normalize(x_enc, dim=-1).T).numpy()
    g_pub = (F.normalize(x_pub, dim=-1) @ F.normalize(x_pub, dim=-1).T).numpy()

    # Row-wise sorted Gram spectrum fingerprint (strictly invariant to Q_u AND row order!)
    sig_enc = np.sort(g_enc, axis=1)
    sig_pub = np.sort(g_pub, axis=1)

    # Pairwise L2 cost matrix between row fingerprints -> Hungarian optimal matching
    cost = np.linalg.norm(sig_enc[:, None, :] - sig_pub[None, :, :], axis=-1)
    row_ind, col_ind = linear_sum_assignment(cost)
    acc = float(np.mean(col_ind == t_perm[row_ind]))

    # Also compute top-5 row-signature nearest match accuracy
    top5_hits = 0
    for i in range(n):
        nn5 = np.argsort(cost[i])[:5]
        if t_perm[i] in nn5:
            top5_hits += 1
    return {
        "gram_hungarian_top1": acc,
        "gram_signature_top5": top5_hits / max(1, n),
    }


@torch.no_grad()
def channel_gram_inversion_attack(
    intercepted: torch.Tensor,
    public_table: torch.Tensor,
    true_ids: torch.Tensor,
    topk: Tuple[int, ...] = (1, 10),
) -> Dict[str, float]:
    """
    Attack 6 (FEGO/Orthogonal-Specific Single-Sample Attack): Channel-Gram Fingerprint EIA.

    For a single concept tensor Z' = Z @ Q_u in R^{C x d_b}, its internal C x C channel
    Gram matrix G' = Z' (Z')^T = Z Z^T is invariant to right-multiplication by Q_u in O(d_b).
    If the adversary possesses a closed public concept dictionary {Z^(v)}, they can match
    the normalized C x C Gram matrix of each intercepted concept against the dictionary!
    Mitigated by: (a) open-vocabulary K-token concept chunking (|V|^K >> 10^70),
    (b) Stiefel/channel-Gram whitening regularization, and (c) isotropic DP noise sigma.
    """
    # intercepted: [N, C, D], public_table: [V, C, D]
    x = intercepted.float()
    ref = public_table.float()
    g_x = torch.matmul(x, x.transpose(-2, -1)).reshape(x.shape[0], -1)
    g_r = torch.matmul(ref, ref.transpose(-2, -1)).reshape(ref.shape[0], -1)
    g_x = F.normalize(g_x, dim=-1)
    g_r = F.normalize(g_r, dim=-1)
    sims = g_x @ g_r.T
    _, indices = torch.topk(sims, k=min(max(topk), ref.shape[0]), dim=-1)
    true_ids = true_ids.reshape(-1, 1).to(indices.device)
    return {
        f"chan_gram_top{k}": (indices[:, : min(k, indices.shape[1])] == true_ids).any(dim=-1).float().mean().item()
        for k in topk
    }


def evaluate_all_attacks(
    plain_table: torch.Tensor,
    test_plain: torch.Tensor,
    test_intercepted: torch.Tensor,
    test_ids: torch.Tensor,
    train_plain_samples: torch.Tensor,
    train_ids: torch.Tensor,
    num_classes: int,
    device: str = "cpu",
    mismatched_gram_ref: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Run all 6 attacks and return a unified security report dictionary."""
    report: Dict[str, float] = {}
    report.update(cosine_nn_inversion_attack(test_intercepted, plain_table, test_ids))
    report.update(ednn_inversion_attack(test_intercepted, plain_table, test_ids))
    report.update(
        permutation_unscramble_attack(test_intercepted, train_plain_samples, plain_table, test_ids)
    )
    report.update(
        learned_mlp_inversion_attack(
            train_plain_samples, train_ids, test_intercepted, test_ids, num_classes, device=device
        )
    )
    report.update(channel_gram_inversion_attack(test_intercepted, plain_table, test_ids))
    # Worst-case oracle Gram attack (adversary holds exact plaintext batch in unknown order)
    n_g = min(96, test_plain.shape[0])
    perm = torch.arange(n_g)
    oracle_gram = gram_matrix_relational_attack(test_intercepted[:n_g], test_plain[:n_g], perm, max_n=n_g)
    report["gram_oracle_top1"] = oracle_gram["gram_hungarian_top1"]
    report["gram_oracle_top5"] = oracle_gram["gram_signature_top5"]

    # Realistic Gram attack (adversary only has noisy/different reference distribution)
    if mismatched_gram_ref is not None:
        real_gram = gram_matrix_relational_attack(
            test_intercepted[:n_g], mismatched_gram_ref[:n_g], perm, max_n=n_g
        )
        report["gram_realistic_top1"] = real_gram["gram_hungarian_top1"]
        report["gram_realistic_top5"] = real_gram["gram_signature_top5"]
    return report

"""
Encrypted Latent-Space Federated Human-in-the-Loop RL (HITL-RL / Latent DPO).

Core Contribution (Theorem 2 — Key-Invariant Encrypted Latent Preference Learning):
Suppose K federated clients hold distinct private orthogonal keys Q_1, ..., Q_K in O(d_b).
For an input prompt x_u, the edge CODEC sends z'_u = Enc(x_u) Q_u to the server GPU.
The server's O(d_b)-equivariant JEPA predictor f_theta proposes candidate encrypted
latent responses y'_{u,w} (preferred / thumbs-up) and y'_{u,l} (dispreferred / thumbs-down)
evaluated locally by the user after decryption on the edge NPU.

In latent space, define the implicit policy log-likelihood energy under Gaussian latent
transitions as:
    log pi_theta(y' | z') = - (1 / 2 tau^2) || f_theta(z') - y' ||_2^2 + const

Then the Encrypted Latent DPO objective:
    L_LDPO(theta; z', y'_w, y'_l) = - log sigma(
        beta * ( [ -||f_theta(z') - y'_w||^2 + ||f_ref(z') - y'_w||^2 ]
               - [ -||f_theta(z') - y'_l||^2 + ||f_ref(z') - y'_l||^2 ] )
    )
satisfies EXACT KEY INVARIANCE:
    L_LDPO(theta; z Q_u, y_w Q_u, y_l Q_u) == L_LDPO(theta; z, y_w, y_l)
    grad_theta L_LDPO(encrypted) == grad_theta L_LDPO(plaintext)

Thus:
1. Users can send ONLY (thumbs-up / thumbs-down bit + encrypted latent trajectory)
   OR local equivariant gradient deltas — NEVER plaintext text or secret key Q_u!
2. Multiple users with different keys collaboratively align the shared server GPU model!
3. Each user can also retain a tiny local personalization residual adapter in their own
   Edge NPU decoder for individualized tone/style without polluting the global model.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from codecpilot.fego import FEGOJEPAPredictor as EquivariantJEPAPredictor
from codecpilot.orthogonal import sample_haar_orthogonal


def encrypted_latent_dpo_loss(
    model: EquivariantJEPAPredictor,
    ref_model: EquivariantJEPAPredictor,
    z_enc: torch.Tensor,
    y_win_enc: torch.Tensor,
    y_lose_enc: torch.Tensor,
    beta: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Key-invariant Encrypted Latent DPO objective computed purely on encrypted tensors.
    """
    pred = model(z_enc)
    with torch.no_grad():
        ref_pred = ref_model(z_enc)

    # Squared L2 distances over (L, C, d_b) — strictly invariant to orthogonal Q_u!
    d_pi_w = (pred - y_win_enc).pow(2).mean(dim=(1, 2, 3))
    d_pi_l = (pred - y_lose_enc).pow(2).mean(dim=(1, 2, 3))
    d_ref_w = (ref_pred - y_win_enc).pow(2).mean(dim=(1, 2, 3))
    d_ref_l = (ref_pred - y_lose_enc).pow(2).mean(dim=(1, 2, 3))

    # Higher margin = policy moves closer to y_win and farther from y_lose relative to ref
    margin = (-d_pi_w + d_ref_w) - (-d_pi_l + d_ref_l)
    loss = -F.logsigmoid(beta * margin).mean()
    # Small anchor MSE to prevent latent drift
    anchor = 0.1 * d_pi_w.mean()
    total = loss + anchor

    with torch.no_grad():
        win_rate = (d_pi_w < d_pi_l).float().mean().item()
        ref_win_rate = (d_ref_w < d_ref_l).float().mean().item()

    return total, {
        "ldpo_loss": total.item(),
        "win_rate": win_rate,
        "ref_win_rate": ref_win_rate,
        "avg_margin": margin.mean().item(),
    }


def run_federated_hitl_experiment(
    base_model: EquivariantJEPAPredictor,
    num_clients: int = 12,
    rounds: int = 15,
    local_steps: int = 5,
    seq_len: int = 8,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, object]:
    """
    Simulate K federated clients, each holding a distinct secret orthogonal key Q_k in O(d_b),
    providing binary thumbs-up/thumbs-down HITL preference pairs in encrypted latent space.

    Also verifies Theorem 2: encrypted LDPO gradients == plaintext LDPO gradients!
    """
    torch.manual_seed(seed)
    C, D = base_model.channels, base_model.fiber_dim
    ref_model = copy.deepcopy(base_model).to(device).eval()
    global_model = copy.deepcopy(base_model).to(device)

    # Underlying ground-truth preferred latent direction (unknown to base_model initially)
    # Represents aligned helpful/safe latent shift across all clients + per-client personalization
    true_global_shift = torch.randn(1, 1, C, 1, device=device) * 0.45

    clients_data = []
    for k in range(num_clients):
        q_k = sample_haar_orthogonal(D, f"fed-client-{k}".encode(), b"round-0", device=device)
        z_plain = torch.randn(24, seq_len, C, D, device=device) * 0.5
        with torch.no_grad():
            base_out = ref_model(z_plain)
        # Preferred latent follows true_global_shift; dispreferred opposes it
        client_bias = torch.randn(1, 1, C, 1, device=device) * 0.12
        y_win_plain = base_out + (true_global_shift + client_bias) * F.normalize(z_plain, dim=-1)
        y_lose_plain = base_out - (true_global_shift - client_bias) * F.normalize(z_plain, dim=-1)

        # Encrypt on edge client with Q_k BEFORE sending to server!
        z_enc = torch.matmul(z_plain, q_k)
        y_win_enc = torch.matmul(y_win_plain, q_k)
        y_lose_enc = torch.matmul(y_lose_plain, q_k)
        clients_data.append(
            {
                "q": q_k,
                "z_plain": z_plain,
                "y_win_plain": y_win_plain,
                "y_lose_plain": y_lose_plain,
                "z_enc": z_enc,
                "y_win_enc": y_win_enc,
                "y_lose_enc": y_lose_enc,
            }
        )

    # Held-out test clients with BRAND NEW unseen secret keys Q_test
    test_z = torch.randn(48, seq_len, C, D, device=device) * 0.5
    with torch.no_grad():
        test_base = ref_model(test_z)
    test_yw = test_base + true_global_shift * F.normalize(test_z, dim=-1)
    test_yl = test_base - true_global_shift * F.normalize(test_z, dim=-1)
    q_test = sample_haar_orthogonal(D, b"unseen-test-client", b"s99", device=device)
    test_z_enc = torch.matmul(test_z, q_test)
    test_yw_enc = torch.matmul(test_yw, q_test)
    test_yl_enc = torch.matmul(test_yl, q_test)

    # Verify Theorem 2: Encrypted LDPO gradient == Plaintext LDPO gradient on Client 0
    m_plain = copy.deepcopy(global_model)
    m_enc = copy.deepcopy(global_model)
    lp, _ = encrypted_latent_dpo_loss(
        m_plain, ref_model, clients_data[0]["z_plain"], clients_data[0]["y_win_plain"], clients_data[0]["y_lose_plain"]
    )
    lp.backward()
    le, _ = encrypted_latent_dpo_loss(
        m_enc, ref_model, clients_data[0]["z_enc"], clients_data[0]["y_win_enc"], clients_data[0]["y_lose_enc"]
    )
    le.backward()
    grad_inv_err = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_plain.parameters(), m_enc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    loss_inv_err = abs(lp.item() - le.item())

    # Federated Averaging rounds over encrypted trajectories
    history: List[Dict[str, float]] = []
    for r in range(rounds):
        global_state = copy.deepcopy(global_model.state_dict())
        accum = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in global_state.items()}

        for c_data in clients_data:
            local_m = copy.deepcopy(global_model)
            opt = torch.optim.AdamW(local_m.parameters(), lr=2e-3, weight_decay=1e-4)
            for _ in range(local_steps):
                opt.zero_grad()
                loss, _ = encrypted_latent_dpo_loss(
                    local_m, ref_model, c_data["z_enc"], c_data["y_win_enc"], c_data["y_lose_enc"], beta=2.0
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local_m.parameters(), 1.0)
                opt.step()
            l_state = local_m.state_dict()
            for k in accum:
                accum[k] += l_state[k].float() / num_clients

        global_model.load_state_dict({k: v.to(global_state[k].dtype) for k, v in accum.items()})

        with torch.no_grad():
            _, test_stats = encrypted_latent_dpo_loss(
                global_model, ref_model, test_z_enc, test_yw_enc, test_yl_enc, beta=2.0
            )
            test_stats["round"] = r + 1
            history.append(test_stats)

    return {
        "num_clients": num_clients,
        "rounds": rounds,
        "ldpo_loss_invariance_err": loss_inv_err,
        "ldpo_grad_invariance_err": grad_inv_err,
        "initial_win_rate": history[0]["ref_win_rate"],
        "final_win_rate": history[-1]["win_rate"],
        "final_margin": history[-1]["avg_margin"],
        "history": history,
    }

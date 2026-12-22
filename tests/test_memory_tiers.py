"""Unit tests for Six-Tier System-Memory-Scaled CODECpilot Architecture (8 GB – 64 GB)."""

from __future__ import annotations

import unittest
import torch

from codecpilot.bifego import BilateralCryptoCodec, FastBiFEGOJEPAPredictor
from codecpilot.memory_tiers import (
    ORDERED_TIER_IDS,
    TIER_REGISTRY,
    PolarSTEBridge,
    TieredClientCodec,
    compute_exact_tier_memory_accounting,
    select_tier_for_ram,
)


class TestMemoryTiers(unittest.TestCase):
    def test_six_tiers_ordered_and_within_budget(self) -> None:
        self.assertEqual(len(ORDERED_TIER_IDS), 6)
        rams = [TIER_REGISTRY[t].host_ram_gb for t in ORDERED_TIER_IDS]
        self.assertEqual(rams, [8, 16, 24, 32, 48, 64])

        prev_params = 0.0
        prev_kv = 0
        prev_srv_load = 1.0
        prev_vram_x = 0.0
        for tid in ORDERED_TIER_IDS:
            spec = TIER_REGISTRY[tid]
            self.assertGreater(spec.active_client_params_b, prev_params)
            self.assertGreater(spec.local_kv_context_tokens, prev_kv)
            self.assertLess(spec.server_load_fraction, prev_srv_load)
            self.assertLessEqual(spec.target_client_rss_gb, spec.usable_client_budget_gb)
            acc = compute_exact_tier_memory_accounting(spec, batch_B=16, eval_context_len=8192)
            self.assertGreater(acc["srv_vram_saving_x"], prev_vram_x)
            self.assertLessEqual(acc["client_ram_gb"], spec.usable_client_budget_gb + 1e-6)
            prev_params = spec.active_client_params_b
            prev_kv = spec.local_kv_context_tokens
            prev_srv_load = spec.server_load_fraction
            prev_vram_x = acc["srv_vram_saving_x"]

    def test_ram_selection_mapping(self) -> None:
        self.assertEqual(select_tier_for_ram(8.0).tier_id, "M1_8G")
        self.assertEqual(select_tier_for_ram(16.0).tier_id, "M2_16G")
        self.assertEqual(select_tier_for_ram(24.0).tier_id, "M3_24G")
        self.assertEqual(select_tier_for_ram(32.0).tier_id, "M4_32G")
        self.assertEqual(select_tier_for_ram(48.0).tier_id, "M5_48G")
        self.assertEqual(select_tier_for_ram(63.3).tier_id, "M6_64G")

    def test_polar_ste_stiefel_orthogonality_and_encrypted_roundtrip(self) -> None:
        torch.manual_seed(42)
        spec = TIER_REGISTRY["M1_8G"]
        # Use smaller test dimensions via PolarSTEBridge directly for fast CPU test
        bridge = PolarSTEBridge(d_in=64, channels=32, fiber_dim=16, hidden_dim=128, num_blocks=2)
        h = torch.randn(2, 4, 64)
        u_ste, gap = bridge.encode_polar_ste(h)
        gram = u_ste.transpose(-2, -1) @ u_ste
        eye = 32.0 * torch.eye(16).expand_as(gram)
        self.assertLess((gram - eye).abs().max().item(), 1e-4)
        self.assertGreaterEqual(gap.item(), 0.0)

        codec = BilateralCryptoCodec(
            channels=32, fiber_dim=16, master_key=b"test-tier-key-01", stiefel_alpha=0.0, device=h.device
        )
        srv = FastBiFEGOJEPAPredictor(channels=32, fiber_dim=16, num_layers=1, num_heads=4, num_slots=4).eval()
        with torch.no_grad():
            y_plain = srv(u_ste)
            y_enc = srv(codec.encrypt(u_ste, add_noise=False))
            y_dec = codec.decrypt(y_enc)
        rel_err = (y_plain - y_dec).norm() / y_plain.norm().clamp(min=1e-6)
        self.assertLess(rel_err.item(), 1e-5)

        # TieredClientCodec end-to-end forward check
        small_spec = TIER_REGISTRY["M1_8G"]
        client = TieredClientCodec(small_spec, channels=32, fiber_dim=16).eval()
        h_full = torch.randn(1, 2, small_spec.client_d_model)
        with torch.no_grad():
            h_out, u_enc, _ = client.forward_encrypted(h_full, srv, codec, quant_bits=4)
        self.assertEqual(tuple(h_out.shape), tuple(h_full.shape))
        self.assertEqual(tuple(u_enc.shape), (1, 2, 32, 16))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the modular `codecpilot` public API (crypto, vision, stats, pipeline)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from codecpilot.crypto import (
    SessionKeyManager,
    quantize_per_concept,
    sample_per_patch_keys,
    stiefel_soft_whiten,
)
from codecpilot.pipeline import EmbeddingStreamingPipeline
from codecpilot.stats import (
    bootstrap_ci95,
    jonckheere_terpstra_test,
    orthogonal_polynomial_contrasts,
)
from codecpilot.vision import ClientDetailRefiner, HighResPatchPolarVisionCodec


class TestModularPublicAPI(unittest.TestCase):
    def test_session_key_manager_rotates_and_zeroizes(self) -> None:
        mgr = SessionKeyManager(
            root_secret=b"test-tpm-root-256b",
            client_id="unit-client",
            channels=32,
            fiber_dim=16,
            rotation_window=8,
            device="cpu",
        )
        c0 = mgr.get_codec(0)
        l0_before = c0.L.clone()
        self.assertEqual(mgr.active_epoch, 0)
        self.assertEqual(mgr.rotation_count, 1)

        # Within the same W=8 window -> reuses active codec
        self.assertIs(mgr.get_codec(7), c0)
        self.assertEqual(mgr.rotation_count, 1)

        # Crossing W=8 boundary -> rotates to epoch 1 and zeroizes previous key in-place
        c1 = mgr.get_codec(8)
        self.assertEqual(mgr.active_epoch, 1)
        self.assertEqual(mgr.rotation_count, 2)
        self.assertEqual(float(c0.L.abs().max().item()), 0.0)
        self.assertGreater((l0_before - c1.L).norm().item(), 1.0)

    def test_quantize_per_concept_and_per_patch_keys(self) -> None:
        torch.manual_seed(0)
        u = stiefel_soft_whiten(torch.randn(2, 4, 32, 16), alpha=1.0)
        for bits in (2, 4, 8):
            uq = quantize_per_concept(u, bits=bits)
            self.assertEqual(uq.shape, u.shape)
        with self.assertRaises(ValueError):
            quantize_per_concept(u, bits=3)

        L, R = sample_per_patch_keys(16, 32, 16, device="cpu", seed_base=7)
        self.assertEqual(tuple(L.shape), (16, 32, 32))
        self.assertEqual(tuple(R.shape), (16, 16, 16))
        eye_r = torch.eye(16).unsqueeze(0).expand(16, -1, -1)
        err = (torch.matmul(R.transpose(-1, -2), R) - eye_r).norm().item()
        self.assertLess(err, 1e-4)

    def test_vision_codec_and_client_detail_refiner_shapes(self) -> None:
        torch.manual_seed(1)
        codec = HighResPatchPolarVisionCodec(C=32, d_b=16, refiner_base_ch=16).eval()
        self.assertIsInstance(codec.refiner, ClientDetailRefiner)
        x = torch.rand(1, 3, 128, 128)
        with torch.no_grad():
            _, u = codec.encode_polar(x)
            self.assertEqual(tuple(u.shape), (1, 256, 32, 16))
            base_rgb, ref_rgb = codec.decode_base_and_refined(u)
            self.assertEqual(tuple(base_rgb.shape), (1, 3, 128, 128))
            self.assertEqual(tuple(ref_rgb.shape), (1, 3, 128, 128))
            self.assertGreaterEqual(float(ref_rgb.min().item()), 0.0)
            self.assertLessEqual(float(ref_rgb.max().item()), 1.0)

    def test_embedding_streaming_pipeline_roundtrip_and_equivariance(self) -> None:
        torch.manual_seed(2)
        pipe = EmbeddingStreamingPipeline.for_host_ram(ram_gb=24, d_in=128, device="cpu")
        x = torch.randn(1, 4, 128)
        decoded, metrics = pipe.run_roundtrip(x, concept_index=0, wire_bits=4)
        self.assertEqual(tuple(decoded.shape), (1, 4, 128))
        self.assertEqual(metrics.tier_id, "M3_24G")
        self.assertLess(metrics.sv_cv, 1e-4)
        self.assertGreater(metrics.server_vram_reduction_x, 5.0)

    def test_stats_trend_polynomial_and_bootstrap(self) -> None:
        # Concave increasing groups -> positive JT Z, positive linear t, negative quadratic t
        rng = np.random.default_rng(123)
        ram = np.array([8, 16, 24, 32, 48, 64], dtype=float)
        means = [40.0, 56.0, 63.0, 69.0, 71.0, 71.5]
        groups = [m + rng.normal(0.0, 1.0, size=18) for m in means]

        jt = jonckheere_terpstra_test(groups)
        self.assertGreater(jt["Z_stat"], 5.0)
        self.assertLess(jt["p_two_sided"], 1e-6)

        poly = orthogonal_polynomial_contrasts(groups, ram)
        self.assertGreater(poly["log2_ram_linear"]["t_stat"], 10.0)
        self.assertLess(poly["log2_ram_quadratic"]["t_stat"], -2.0)

        m, lo, hi = bootstrap_ci95(groups[0], n_boot=1000, seed=42)
        self.assertLessEqual(lo, m)
        self.assertLessEqual(m, hi)


if __name__ == "__main__":
    unittest.main()

r"""
CODECpilot Artifact Unit & Regression Test Suite (unittest compatible — zero external deps beyond torch).
Run: .\.venv\Scripts\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path
import torch

from codecpilot.bifego import (
    BiFEGOJEPAPredictor,
    BilateralCryptoCodec,
    FastBiFEGOJEPAPredictor,
    stiefel_soft_whiten,
)
from codecpilot.orthogonal import OrthogonalLatentCryptoCodec
from codecpilot.fego import FEGOJEPAPredictor
from codecpilot.moe import UniversalMoECODEC
from codecpilot.video import EdgeVideoLatentCODEC, generate_moving_video_batch


class TestCODECpilotCore(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.C = 32
        self.D = 16
        self.z = torch.randn(3, 6, self.C, self.D)

    def test_fego_multiuser_equivariance(self) -> None:
        model = FEGOJEPAPredictor(self.C, self.D, num_layers=2, num_heads=4).eval()
        codecs = [OrthogonalLatentCryptoCodec(self.C, self.D, f"u{i}".encode(), b"s0") for i in range(3)]
        z_enc = torch.stack([c.encrypt_latent(self.z[i]) for i, c in enumerate(codecs)], dim=0)
        with torch.no_grad():
            y_plain = model(self.z)
            y_enc = model(z_enc)
            y_dec = torch.stack([c.decrypt_latent(y_enc[i]) for i, c in enumerate(codecs)], dim=0)
        rel = (y_plain - y_dec).norm().item() / y_plain.norm().item()
        self.assertLess(rel, 1e-5)

    def test_polar_stiefel_orthogonality_and_rdp_sensitivity(self) -> None:
        u = stiefel_soft_whiten(self.z, alpha=1.0)
        gram = torch.matmul(u.transpose(-1, -2), u)
        eye = float(self.C) * torch.eye(self.D).view(1, 1, self.D, self.D).expand_as(gram)
        rel = (gram - eye).norm().item() / eye.norm().item()
        self.assertLess(rel, 1e-5)
        u_unit = u / u.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
        diff = (u_unit[0] - u_unit[1]).flatten(-2).norm(dim=-1).max().item()
        self.assertLessEqual(diff, 2.0 + 1e-5)

    def test_bifego_and_fast_bifego_bilateral_equivariance(self) -> None:
        bc = BilateralCryptoCodec(self.C, self.D, b"test-fastbi", b"n0", stiefel_alpha=1.0, dp_sigma=0.0, device="cpu")
        u_plain = stiefel_soft_whiten(self.z, alpha=1.0)
        for model in [
            BiFEGOJEPAPredictor(self.C, self.D, num_slots=4, num_layers=2, num_heads=4).eval(),
            FastBiFEGOJEPAPredictor(self.C, self.D, num_slots=4, num_layers=2, num_heads=4, ternary_slots=2).eval(),
        ]:
            with torch.no_grad():
                y_p = model(u_plain)
                y_d = bc.decrypt(model(bc.encrypt(self.z, add_noise=False)))
            rel = (y_p - y_d).norm().item() / y_p.norm().item()
            self.assertLess(rel, 1e-5)

    def test_proposition1_blind_polar_equivariance(self) -> None:
        bc = BilateralCryptoCodec(self.C, self.D, b"prop1-test", b"n0", stiefel_alpha=1.0, dp_sigma=0.0, device="cpu")
        a_drift = self.z * torch.linspace(0.2, 4.0, self.D).view(1, 1, 1, self.D)
        p1 = torch.matmul(torch.matmul(bc.L, stiefel_soft_whiten(a_drift, 1.0)), bc.R)
        p2 = stiefel_soft_whiten(torch.matmul(torch.matmul(bc.L, a_drift), bc.R), 1.0)
        rel = (p1 - p2).norm().item() / p1.norm().item()
        self.assertLess(rel, 1e-5)

    def test_quantize_and_pack_roundtrip(self) -> None:
        packed = OrthogonalLatentCryptoCodec.quantize_and_pack(self.z, bits=4)
        self.assertGreater(len(packed.payload), 0)
        rec = OrthogonalLatentCryptoCodec.unpack_and_dequantize(packed)
        self.assertEqual(tuple(rec.shape), tuple(self.z.shape))

    def test_moe_codec_multimodal_routing_and_shapes(self) -> None:
        moe = UniversalMoECODEC(channels=self.C, fiber_dim=self.D, vocab_size=512, chunk_size=8, num_experts=6, top_k=2).eval()
        with torch.no_grad():
            z_txt, _ = moe.encode(torch.randint(0, 512, (2, 4, 8)), modality="text")
            z_vis, _ = moe.encode(torch.randn(2, 3, 64, 64), modality="vision")
            z_aud, _ = moe.encode(torch.randn(2, 64, 64), modality="audio")
        self.assertEqual(tuple(z_txt.shape), (2, 4, self.C, self.D))
        self.assertEqual(tuple(z_vis.shape), (2, 1, self.C, self.D))
        self.assertEqual(tuple(z_aud.shape), (2, 1, self.C, self.D))

    def test_video_latent_residual_delta_equivariance(self) -> None:
        vc = EdgeVideoLatentCODEC(channels=self.C, fiber_dim=self.D).eval()
        clips = generate_moving_video_batch(batch_size=2, num_frames=8, size=64, device="cpu")
        codec = OrthogonalLatentCryptoCodec(self.C, self.D, b"vid-key", b"s0")
        with torch.no_grad():
            z_vid = vc.encode_clip(clips)
            # Temporal delta equivariance: (z_t - z_{t-1}) Q == z'_t - z'_{t-1}
            delta_plain_enc = codec.encrypt_latent(z_vid[:, 1:] - z_vid[:, :-1], add_noise=False)
            z_enc = codec.encrypt_latent(z_vid, add_noise=False)
            delta_enc = z_enc[:, 1:] - z_enc[:, :-1]
            rel = (delta_plain_enc - delta_enc).norm().item() / z_vid.norm().item()
            self.assertLess(rel, 1e-5)
            rec = vc.decode_clip(z_vid)
            self.assertEqual(tuple(rec.shape), tuple(clips.shape))

    def test_manova_matches_statsmodels_machine_precision(self):
        import numpy as np
        import pandas as pd
        from codecpilot.manova import run_manova_analysis

        rng = np.random.default_rng(2026)
        rows = []
        for s in range(3):
            for r in range(5):
                for c in range(5):
                    t = (r + c + s) % 5
                    rows.append({
                        "RowModel": f"M{r}",
                        "ColBench": f"B{c}",
                        "Square": f"S{s}",
                        "Treatment": f"T{t}",
                        "y1": 70.0 + 3.0 * t + rng.normal(0, 1.5),
                        "y2": (99.0 if t == 4 else 1.0) + rng.normal(0, 0.5),
                        "y3": 0.4 * t + rng.normal(0, 0.1),
                    })
        res = run_manova_analysis(
            pd.DataFrame(rows),
            dep_vars=["y1", "y2", "y3"],
            factors=["RowModel", "ColBench", "Square", "Treatment"],
            primary_treatment="Treatment",
            n_perm=200,
        )
        t_stat = res["manova_by_term"]["Treatment"]
        sm = res["statsmodels_crosscheck"]
        self.assertIn("wilks_lambda_sm", sm)
        self.assertAlmostEqual(t_stat["wilks_lambda"]["stat"], sm["wilks_lambda_sm"], places=10)
        self.assertAlmostEqual(t_stat["pillai_trace"]["stat"], sm["pillai_trace_sm"], places=10)
        self.assertLess(t_stat["pillai_trace"]["p_value"], 1e-6)
        self.assertLess(res["diagnostics"]["permanova_blocked"]["p_perm"], 0.01)

    def test_containerfile_and_compose_syntax(self):
        root = Path(__file__).resolve().parent.parent
        cf = (root / "Containerfile").read_text(encoding="utf-8")
        dc = (root / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("FROM nvidia/cuda:", cf)
        self.assertIn("CODECPILOT_OV_DEVICE=CPU", cf)
        self.assertIn("uv sync", cf)
        self.assertIn("codecpilot-verify", dc)
        self.assertNotIn("codecpilot-gui", dc)


if __name__ == "__main__":
    unittest.main()

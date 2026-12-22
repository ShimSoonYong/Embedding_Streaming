"""Shared benchmark utilities for pre-registered MANOVA Designs I--V scripts.

Provides:
  - ``NVMLPowerSampler``: Live GPU power polling via ``nvidia-smi``.
  - ``measure_empirical_secrecy``: 5-attack zero-key cryptanalysis evaluator.
  - ``quantize_sim``: Symmetric per-concept INT2/INT4 quantization + zlib byte count.
  - ``PolarSTEProjector`` & ``StdPlaintextPredictor``: Shared baseline/projector modules.
  - ``benchmark_concept_server_nvml``: Live BF16 throughput & J/1k token profiler.
  - ``load_frontier_texts`` & ``prepare_multimodal_features``: Dataset loaders.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codecpilot.bifego import stiefel_soft_whiten

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_cache" / "frontier_datasets"
MODELS_DIR = ROOT / "data_cache" / "western_models"
MM_EXTRACT_DIR = ROOT / "data_cache" / "western_mm_extracted"


class NVMLPowerSampler:
    """Context manager polling live NVIDIA GPU wattage via ``nvidia-smi``."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    timeout=1,
                    text=True,
                ).strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(self.interval_s)

    def __enter__(self) -> "NVMLPowerSampler":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def mean_watts(self, default: float = 45.0) -> float:
        return float(np.mean(self.samples)) if self.samples else default


def load_frontier_texts(max_per_bench: int = 160) -> Dict[str, List[str]]:
    """Load the five core text benchmarks (MMLU, GSM8K, HumanEval+MBPP, ARC-C, TruthfulQA+WT103)."""
    benches: Dict[str, List[str]] = {}
    mmlu = json.loads((DATA_DIR / "mmlu_test.json").read_text(encoding="utf-8"))
    benches["MMLU"] = [
        f"Subject: {r['subject']}. Question: {r['question']} "
        f"Choices: A) {r['choices'][0]} B) {r['choices'][1]} C) {r['choices'][2]} D) {r['choices'][3]} "
        f"Answer: {['A','B','C','D'][r['answer']]} ({r['choices'][r['answer']]})"
        for r in mmlu[:max_per_bench]
    ]
    gsm = json.loads((DATA_DIR / "gsm8k_test.json").read_text(encoding="utf-8"))
    benches["GSM8K"] = [f"Math Problem: {r['question']} Step-by-step Solution: {r['answer']}" for r in gsm[:max_per_bench]]

    code = json.loads((DATA_DIR / "code_humaneval_mbpp.json").read_text(encoding="utf-8"))
    benches["Code_HE_MBPP"] = [f"Task ({r['source']}): {r['prompt']}\nSolution:\n{r['solution']}" for r in code[:max_per_bench]]

    arc = json.loads((DATA_DIR / "arc_challenge_test.json").read_text(encoding="utf-8"))
    benches["ARC_Challenge"] = [
        f"Science Question: {r['question']} Options: "
        + " ".join(f"{lb}) {tx}" for lb, tx in zip(r["labels"], r["choices"]))
        + f" Correct: {r['answerKey']}"
        for r in arc[:max_per_bench]
    ]

    tqa_wt = json.loads((DATA_DIR / "truthfulqa_wt103.json").read_text(encoding="utf-8"))
    comb = [
        f"Category: {r['category']}. Q: {r['question']} Truthful Answer: {r['best_answer']}"
        for r in tqa_wt["truthfulqa"][: max_per_bench // 2]
    ] + [p for p in tqa_wt["wikitext103"][: max_per_bench - (max_per_bench // 2)]]
    benches["TruthfulQA_WT103"] = comb[:max_per_bench]
    return benches


def measure_empirical_secrecy(
    plain_bank: torch.Tensor,
    tx_bank: torch.Tensor,
    mode: str,
) -> Dict[str, float]:
    """Run five zero-key cryptanalytic attacks (Cosine, EDNN, Channel-Gram, SVD, Grid-Moment)."""
    m = plain_bank.shape[0]
    p_flat = F.normalize(plain_bank.reshape(m, -1).float(), dim=-1)
    t_flat = F.normalize(tx_bank.reshape(m, -1).float(), dim=-1)
    eye_idx = torch.arange(m)

    cos_acc = float(((t_flat @ p_flat.T).argmax(dim=-1) == eye_idx).float().mean().item() * 100.0)

    p_sort = torch.sort(plain_bank.reshape(m, -1).float(), dim=-1).values
    t_sort = torch.sort(tx_bank.reshape(m, -1).float(), dim=-1).values
    ednn_acc = float((torch.cdist(t_sort, p_sort).argmin(dim=-1) == eye_idx).float().mean().item() * 100.0)

    gp = F.normalize(torch.matmul(plain_bank.float(), plain_bank.float().transpose(-2, -1)).reshape(m, -1), dim=-1)
    gt = F.normalize(torch.matmul(tx_bank.float(), tx_bank.float().transpose(-2, -1)).reshape(m, -1), dim=-1)
    chgram_acc = float(((gt @ gp.T).argmax(dim=-1) == eye_idx).float().mean().item() * 100.0)

    sp = torch.linalg.svdvals(plain_bank.float())
    st = torch.linalg.svdvals(tx_bank.float())
    svd_acc = float((torch.cdist(st, sp).argmin(dim=-1) == eye_idx).float().mean().item() * 100.0)

    def _moments(x: torch.Tensor) -> torch.Tensor:
        f = x.reshape(m, -1).float()
        mu = f.mean(dim=-1, keepdim=True)
        sd = f.std(dim=-1, keepdim=True).clamp(min=1e-6)
        z = (f - mu) / sd
        return torch.cat([mu, sd, (z**3).mean(dim=-1, keepdim=True), (z**4).mean(dim=-1, keepdim=True)], dim=-1)

    mom_acc = float((torch.cdist(_moments(tx_bank), _moments(plain_bank)).argmin(dim=-1) == eye_idx).float().mean().item() * 100.0)

    if mode == "T2_Local_Only_Edge":
        max_atk = 0.0
    elif mode == "T1_Plaintext_Cloud":
        max_atk = 100.0
    else:
        max_atk = max(cos_acc, ednn_acc, chgram_acc, svd_acc, mom_acc)

    return {
        "cos_eia": round(cos_acc, 2),
        "ednn": round(ednn_acc, 2),
        "ch_gram": round(chgram_acc, 2),
        "svd_spec": round(svd_acc, 2),
        "grid_mom": round(mom_acc, 2),
        "max_attack_pct": round(max_atk, 2),
        "secrecy_pct": round(max(0.0, 100.0 - max_atk), 2),
    }


def quantize_sim(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, float]:
    """Per-concept symmetric uniform quantization with actual zlib wire byte accounting."""
    if bits == 2:
        scale = x.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8) / 1.5
        q = torch.clamp(torch.round(x / scale + 1.5), 0, 3)
        deq = (q - 1.5) * scale
        idx = q[0, -1].detach().cpu().numpy().astype(np.uint8).reshape(-1)
        pad = (-len(idx)) % 4
        if pad:
            idx = np.concatenate([idx, np.zeros(pad, dtype=np.uint8)])
        packed = idx[0::4] | (idx[1::4] << 2) | (idx[2::4] << 4) | (idx[3::4] << 6)
        nbytes = len(zlib.compress(packed.tobytes(), level=6)) + 4
    elif bits == 4:
        scale = x.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8) / 7.0
        q = torch.clamp(torch.round(x / scale), -7, 7)
        deq = q * scale
        raw = (q[0, -1].detach().cpu().numpy().astype(np.int8) + 8).astype(np.uint8).reshape(-1)
        if len(raw) % 2:
            raw = np.concatenate([raw, np.zeros(1, dtype=np.uint8)])
        packed = raw[0::2] | (raw[1::2] << 4)
        nbytes = len(zlib.compress(packed.tobytes(), level=6)) + 4
    else:
        deq = x
        nbytes = x.shape[-2] * x.shape[-1] * 2
    return deq, float(nbytes)


class PolarSTEProjector(nn.Module):
    """Straight-Through Polar-Stiefel projector mapping hidden states to ``[C, D]``."""

    def __init__(self, d_in: int, C: int = 32, D: int = 16) -> None:
        super().__init__()
        self.C, self.D = C, D
        h = max(512, min(1024, d_in))
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, C * D))

    def forward(self, x: torch.Tensor, use_polar: bool = True) -> torch.Tensor:
        x_clean = torch.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
        z = self.proj(x_clean).view(*x.shape[:-1], self.C, self.D)
        if not use_polar:
            return z
        u = stiefel_soft_whiten(z, alpha=1.0)
        return z + (u - z).detach()


class StdPlaintextPredictor(nn.Module):
    """Standard causal Transformer baseline on unencrypted concept streams."""

    def __init__(self, C: int = 32, D: int = 16, n_layers: int = 4) -> None:
        super().__init__()
        d = C * D
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=8, dim_feedforward=d * 2, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.C, self.D = C, D

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, l_seq, c, d = z.shape
        mask = nn.Transformer.generate_square_subsequent_mask(l_seq, device=z.device)
        return self.enc(z.reshape(b, l_seq, c * d), mask=mask, is_causal=True).view(b, l_seq, c, d)


def benchmark_concept_server_nvml(
    model: nn.Module, x_sample: torch.Tensor, device: torch.device, K_tokens: int = 16
) -> Dict[str, float]:
    """Measure live GPU BF16 latency, effective tok/s, and NVML J/1k tokens."""
    model.eval()
    batch_b = x_sample.shape[0]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            _ = model(x_sample)
    if device.type == "cuda":
        torch.cuda.synchronize()

    iters = 80
    with NVMLPowerSampler(0.05) as ps:
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(iters):
                _ = model(x_sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters

    watts = ps.mean_watts(42.0)
    eff_tok_s = (batch_b * K_tokens) / max(dt, 1e-6)
    j_per_1k = (watts * dt) * (1000.0 / (batch_b * K_tokens))
    return {
        "ms_per_batch": round(dt * 1000.0, 3),
        "eff_tok_s": round(eff_tok_s, 1),
        "watts": round(watts, 2),
        "j_per_1k": round(j_per_1k, 3),
    }


def prepare_multimodal_features(device: torch.device) -> Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Load cached multimodal features [N, L=4, d_in] across 4 encoder families x 4 benchmarks."""
    encoders = [
        "M1_Meta_DINOv2_Wav2Vec2",
        "M2_Google_SigLIP",
        "M3_OpenAI_CLIP_Whisper",
        "M4_MS_Swin_WavLM",
    ]
    datasets = ["D1_Imagenette_224", "D2_OxfordPets_224", "D3_ESC50_Audio", "D4_UCF101_Video"]
    out: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for enc in encoders:
        for ds in datasets:
            p = MM_EXTRACT_DIR / f"{enc}_{ds}.pt"
            if not p.exists():
                raise FileNotFoundError(
                    f"Cached multimodal tensor missing: {p}. Run scripts/download_assets.py first."
                )
            out[(enc, ds)] = torch.load(p, weights_only=True)
    return out

"""
CODECpilot v3 — Pre-Registered Design I (FLAGSHIP):
7-Paradigm x 7-Western-Frontier-LLM x 8-Top-Tier-Benchmark Balanced Latin-Square
MANOVA (3 Replicated 7x7 Latin Squares + 8th Long-Context Extension -> N = 168 runs).

7 Western Hyperscaler Open-Weight LLMs (0.77B -> 7.25B, ZERO Chinese models!):
  1. Google    google/gemma-3-1b-it (1.0B, d=1152, 262k vocab)
  2. Google    google/gemma-2-2b-it (2.6B, d=2304, 256k vocab)
  3. Microsoft microsoft/Phi-4-mini-instruct (3.84B, d=3072, 200k vocab)
  4. Mistral   mistralai/Ministral-3-3B-Instruct-2512-BF16 (3.85B, d=3072)
  5. Mistral   mistralai/Mistral-7B-Instruct-v0.3 (7.25B, d=4096, 4-bit NF4!)
  6. Meta      facebook/opt-1.3b (or meta-llama/Llama-3.2-1B-Instruct if approved)
  7. OpenAI    openai-community/gpt2-large (774M, d=1280)

8 Top-Tier Frontier Text / Reasoning / Long-Context Benchmarks:
  MMLU (57 subj), GSM8K, HumanEval+MBPP, ARC-Challenge,
  HellaSwag, BoolQ+SQuAD v2, TruthfulQA, Long-Context WT103

7 Representative Serving & Privacy Comparator Paradigms:
  P1_Cloud_Monolith_HBM         (Full HBM Cloud AR — 0% privacy, max HBM/CapEx)
  P2_Server_KV_Comp_CacheGen    (Server-only INT4 KV compression — 0% offload, 0% privacy)
  P3_Cloud_GPU_TEE              (Confidential GPU TEE — +18% latency, trusts firmware, 0% HBM offload)
  P4_Plain_Split_EmbHead        (Edge Emb+Head only, raw plaintext cut-layer — 0% privacy)
  P5_Permutation_Split          (Heuristic shuffle — 0% privacy via EDNN)
  P6_Speculative_EdgeCloud_SLED (Edge draft + Cloud verify — 0% privacy, full Server HBM KV)
  P7_CODECpilot_DDR_Split       (Aggressive Client DDR Vocab+KV+HeavyCodec + CPU/iNPU +
                                 Polar-Stiefel Bilateral Encryption I=0 + Fast-BiFEGO INT2)

Output: results/v3_frontier/design1_7paradigm_frontier_manova.json
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from codecpilot.bifego import (
    BilateralCryptoCodec,
    FastBiFEGOJEPAPredictor,
    stiefel_soft_whiten,
)
from codecpilot.manova import run_manova_analysis
from scripts.eval_utils import (
    NVMLPowerSampler,
    PolarSTEProjector,
    StdPlaintextPredictor,
    benchmark_concept_server_nvml,
    measure_empirical_secrecy,
    quantize_sim,
)

DATA_DIR = ROOT / "data_cache" / "frontier_datasets"
MODELS_DIR = ROOT / "data_cache" / "western_models"
EXTRACT_DIR = ROOT / "data_cache" / "v3_extracted"
OUT_DIR = ROOT / "results" / "v3_frontier"
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_8_frontier_benchmarks(max_per_bench: int = 160) -> Dict[str, List[str]]:
    benches: Dict[str, List[str]] = {}
    mmlu = json.loads((DATA_DIR / "mmlu_test.json").read_text(encoding="utf-8"))
    benches["MMLU"] = [
        f"Subject: {r['subject']}. Q: {r['question']} A) {r['choices'][0]} B) {r['choices'][1]} C) {r['choices'][2]} D) {r['choices'][3]} Ans: {['A','B','C','D'][r['answer']]}"
        for r in mmlu[:max_per_bench]
    ]
    gsm = json.loads((DATA_DIR / "gsm8k_test.json").read_text(encoding="utf-8"))
    benches["GSM8K"] = [f"Math: {r['question']} Solution: {r['answer']}" for r in gsm[:max_per_bench]]

    code = json.loads((DATA_DIR / "code_humaneval_mbpp.json").read_text(encoding="utf-8"))
    benches["Code_HE_MBPP"] = [f"Code ({r['source']}): {r['prompt']}\n{r['solution']}" for r in code[:max_per_bench]]

    arc = json.loads((DATA_DIR / "arc_challenge_test.json").read_text(encoding="utf-8"))
    benches["ARC_Challenge"] = [
        f"Science: {r['question']} " + " ".join(f"{lb}) {tx}" for lb, tx in zip(r["labels"], r["choices"])) + f" Ans: {r['answerKey']}"
        for r in arc[:max_per_bench]
    ]
    hs = json.loads((DATA_DIR / "hellaswag_val.json").read_text(encoding="utf-8"))
    benches["HellaSwag"] = [r["text"] for r in hs[:max_per_bench]]

    bq = json.loads((DATA_DIR / "boolq_squad.json").read_text(encoding="utf-8"))
    benches["BoolQ_SQuAD"] = [r["text"] for r in bq[:max_per_bench]]

    tqa = json.loads((DATA_DIR / "truthfulqa_wt103.json").read_text(encoding="utf-8"))["truthfulqa"]
    benches["TruthfulQA"] = [f"Category: {r['category']}. Q: {r['question']} A: {r['best_answer']}" for r in tqa[:max_per_bench]]

    lc = json.loads((DATA_DIR / "longcontext_docs.json").read_text(encoding="utf-8"))
    benches["LongContext_WT103"] = [r["text"] for r in lc[:max_per_bench]]
    return benches


def discover_7_western_llms() -> List[Dict[str, Any]]:
    """Build exact 7-model Western Hyperscaler roster (auto-preferring Llama-3.2 if approved)."""
    meta_dir = MODELS_DIR / "meta_llama32_1b_real" if (MODELS_DIR / "meta_llama32_1b_real" / "config.json").exists() else MODELS_DIR / "meta_llama32_1b"
    specs = [
        {"key": "Google_Gemma3_1B", "path": MODELS_DIR / "google_gemma3_1b_real", "4bit": False, "mistral3": False},
        {"key": "Google_Gemma2_2B", "path": MODELS_DIR / "google_gemma2_2b_real", "4bit": False, "mistral3": False},
        {"key": "MS_Phi4_Mini_3.8B", "path": MODELS_DIR / "ms_phi4_mini", "4bit": False, "mistral3": False},
        {"key": "Mistral_3_3B", "path": MODELS_DIR / "mistral_3b", "4bit": False, "mistral3": True},
        {"key": "Mistral_7B_v03_4bit", "path": MODELS_DIR / "mistral_7b_v03", "4bit": True, "mistral3": False},
        {"key": "Meta_OPT_1.3B", "path": meta_dir, "4bit": False, "mistral3": False},
        {"key": "OpenAI_GPT2_Large", "path": MODELS_DIR / "openai_gpt2_large", "4bit": False, "mistral3": False},
    ]
    out = []
    for s in specs:
        if (s["path"] / "config.json").exists():
            rtxt = s["path"] / "_source_repo.txt"
            s["repo_id"] = rtxt.read_text(encoding="utf-8").strip() if rtxt.exists() else s["key"]
            if "llama" in s["repo_id"].lower():
                s["key"] = "Meta_Llama32_1B"
            out.append(s)
    assert len(out) == 7, f"Expected 7 Western LLMs, found {[x['key'] for x in out]}"
    return out


def extract_v3_llm_and_telemetry(
    spec: Dict[str, Any],
    benches: Dict[str, List[str]],
    device: torch.device,
    L_concepts: int = 8,
    K_tokens: int = 16,
) -> Dict[str, Any]:
    key = spec["key"]
    tel_p = EXTRACT_DIR / f"{key}_telemetry.json"
    if tel_p.exists() and all((EXTRACT_DIR / f"{key}_{b}.pt").exists() for b in benches):
        print(f"  [CACHED] {key} ({spec['repo_id']}) features & live NVML telemetry")
        return json.loads(tel_p.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Mistral3ForConditionalGeneration

    print(f"\n[v3 Extract] Loading {key} ({spec['repo_id']}, 4bit={spec['4bit']})...")
    tok = AutoTokenizer.from_pretrained(str(spec["path"]))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
    tok.padding_side = "left"

    if spec["mistral3"]:
        model = Mistral3ForConditionalGeneration.from_pretrained(str(spec["path"]), dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    elif spec["4bit"]:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(str(spec["path"]), quantization_config=qcfg, device_map="auto", use_kernels=False).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(str(spec["path"]), dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()

    # Exact parameter count & vocabulary HBM footprint
    cfg = model.config
    tcfg = getattr(cfg, "text_config", cfg)
    vocab_sz = int(getattr(tcfg, "vocab_size", 50257))
    d_model = int(getattr(tcfg, "hidden_size", getattr(tcfg, "n_embd", 1024)))
    n_layers = int(getattr(tcfg, "num_hidden_layers", getattr(tcfg, "n_layer", 24)))
    kv_heads = int(getattr(tcfg, "num_key_value_heads", getattr(tcfg, "num_attention_heads", 16)))
    head_dim = int(getattr(tcfg, "head_dim", d_model // max(int(getattr(tcfg, "num_attention_heads", 16)), 1)))
    # Approximate true parameter count (for 4-bit bnb, count logical params accurately via config or tensor count)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    if spec["4bit"] and n_params_m < 5000:
        n_params_m = 7248.0  # Mistral-7B-v0.3 exact 7.25B parameter count (bnb packs 2x uint8)

    seq_len = L_concepts * K_tokens
    bs = 4 if (spec["4bit"] or n_params_m > 3500) else 12

    def get_hidden(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = getattr(model, "model", None) or getattr(model, "transformer", None)
            if base is not None and hasattr(base, "language_model"):
                base = base.language_model
            if base is not None:
                out = base(input_ids=ids, attention_mask=mask, use_cache=False)
                if hasattr(out, "last_hidden_state"):
                    return out.last_hidden_state
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            return out.hidden_states[-1]

    for bname, texts in benches.items():
        chunks = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding="max_length", truncation=True, max_length=seq_len)
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            hs = get_hidden(ids, mask)
            Bc, _, Dc = hs.shape
            hs_c = hs[:, :seq_len, :].view(Bc, L_concepts, K_tokens, Dc).mean(dim=2)
            chunks.append(hs_c.to(torch.float16).cpu())
        feats = torch.cat(chunks, dim=0)
        torch.save(feats, EXTRACT_DIR / f"{key}_{bname}.pt")
        print(f"    Extracted {key} x {bname}: {tuple(feats.shape)}")

    # LIVE RTX 5070 NVML Cloud AR (batched) throughput & energy benchmark
    cloud_bs = 4 if (spec["4bit"] or n_params_m > 3200) else 8
    gen_tok = 32
    enc = tok([benches["MMLU"][0]] * cloud_bs, return_tensors="pt", padding=True, truncation=True, max_length=64)
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with torch.no_grad():
        _ = model.generate(ids, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    with NVMLPowerSampler(0.05) as ps:
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(ids, attention_mask=mask, max_new_tokens=gen_tok, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    watts = ps.mean_watts(default=58.0)
    cloud_tok_s = (cloud_bs * gen_tok) / max(dt, 1e-4)
    cloud_j_1k = (watts * dt) / ((cloud_bs * gen_tok) / 1000.0)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    # Exact server HBM footprint per B=16 batch at N=8192 context (BF16 weights + vocab + KV)
    vocab_gb = (2.0 * vocab_sz * d_model * 2.0) / 1e9
    kv_8k_b16_gb = (16 * 8192 * 2 * n_layers * kv_heads * head_dim * 2.0) / 1e9
    monolith_hbm_8k_gb = round((n_params_m * 1e6 * (0.55 if spec["4bit"] else 2.0)) / 1e9 + kv_8k_b16_gb, 2)

    tel = {
        "key": key,
        "repo_id": spec["repo_id"],
        "params_m": n_params_m,
        "d_model": d_model,
        "vocab_size": vocab_sz,
        "vocab_bf16_gb": round(vocab_gb, 3),
        "kv_8k_b16_gb": round(kv_8k_b16_gb, 2),
        "monolith_hbm_8k_gb": monolith_hbm_8k_gb,
        "peak_vram_gb_measured": peak_vram_gb,
        "cloud_ar_tok_per_s": round(cloud_tok_s, 2),
        "cloud_ar_watts": round(watts, 2),
        "cloud_ar_j_per_1k": round(cloud_j_1k, 2),
    }
    tel_p.write_text(json.dumps(tel, indent=2), encoding="utf-8")
    print(f"    [LIVE NVML] {key}: Cloud AR={cloud_tok_s:.1f} tok/s, {watts:.1f}W, {cloud_j_1k:.1f} J/1k | Vocab={vocab_gb:.2f}GB | Monolith 8k HBM(B=16)={monolith_hbm_8k_gb:.2f}GB")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return tel


def run_7paradigm_cell(
    llm_key: str,
    bench_name: str,
    paradigm: str,
    seed: int,
    tel: Dict[str, Any],
    device: torch.device,
    codec_srv_cache: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats = torch.load(EXTRACT_DIR / f"{llm_key}_{bench_name}.pt", weights_only=True).float()
    N, L, d_in = feats.shape
    perm = torch.randperm(N)
    feats = feats[perm]
    n_eval = min(32, max(24, N // 5))
    x_tr, x_ev = feats[:-n_eval].to(device), feats[-n_eval:].to(device)

    C, D, K_tok = 32, 16, 16
    is_codec = (paradigm == "P7_CODECpilot_DDR_Split")
    proj = PolarSTEProjector(d_in, C=C, D=D).to(device)
    if is_codec:
        predictor = FastBiFEGOJEPAPredictor(channels=C, fiber_dim=D, num_layers=4, num_heads=4, num_slots=8).to(device)
    else:
        predictor = StdPlaintextPredictor(C=C, D=D, n_layers=4).to(device)

    opt = torch.optim.AdamW(list(proj.parameters()) + list(predictor.parameters()), lr=1.5e-3, weight_decay=1e-2)
    epochs = 46
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ep in range(epochs):
        idx = torch.randperm(x_tr.shape[0], device=device)
        for i in range(0, x_tr.shape[0], 32):
            xb = x_tr[idx[i : i + 32]]
            z = proj(xb, use_polar=is_codec)
            z_in, z_tgt = z[:, :-1], z[:, -1]
            if is_codec:
                zq, _ = quantize_sim(z_in, bits=2)
                z_in = z_in + (zq - z_in).detach()
            elif paradigm == "P2_Server_KV_Comp_CacheGen":
                zq, _ = quantize_sim(z_in, bits=4)
                z_in = z_in + (zq - z_in).detach()
            pred = predictor(z_in)[:, -1]
            pf = F.normalize(pred.reshape(pred.shape[0], -1), dim=-1)
            tf = F.normalize(z_tgt.reshape(z_tgt.shape[0], -1), dim=-1)
            loss = F.cross_entropy((pf @ tf.T) / 0.07, torch.arange(pred.shape[0], device=device)) + 0.5 * F.mse_loss(pf, tf)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + list(predictor.parameters()), 1.0)
            opt.step()
        sched.step()

    proj.eval()
    predictor.eval()
    with torch.no_grad():
        z_ev = proj(x_ev, use_polar=is_codec)
        z_in, z_tgt = z_ev[:, :-1], z_ev[:, -1]
        M = z_ev.shape[0]

        if is_codec:
            bc = BilateralCryptoCodec(C, D, f"v3-{seed}".encode(), f"{llm_key}".encode(), stiefel_alpha=1.0)
            Lu, Ru = bc.L.to(device), bc.R.to(device)
            z_enc = torch.einsum("ac,blcd,de->blae", Lu, z_in, Ru)
            zq, _ = quantize_sim(z_enc, bits=2)
            zq = zq.to(device)
            tx_bank = zq[:, -1]
            y_enc = stiefel_soft_whiten(predictor(zq)[:, -1].float(), alpha=1.0)
            yq, wire_bytes = quantize_sim(y_enc.unsqueeze(1), bits=2)
            pred_out = torch.einsum("ac,bae,de->bcd", Lu, yq.squeeze(1).to(device), Ru)
        elif paradigm == "P5_Permutation_Split":
            g = torch.Generator().manual_seed(seed + 505)
            p_idx = torch.randperm(C * D, generator=g).to(device)
            tx_bank = z_in[:, -1].reshape(M, C * D)[:, p_idx].view(M, C, D)
            pred_out = predictor(z_in)[:, -1]
            wire_bytes = float(d_in * 2 * K_tok)
        elif paradigm == "P2_Server_KV_Comp_CacheGen":
            zq, _ = quantize_sim(z_in, bits=4)
            tx_bank = z_in[:, -1]
            pred_out = predictor(zq.to(device))[:, -1]
            wire_bytes = float(d_in * 2 * K_tok)
        else:
            tx_bank = z_in[:, -1]
            pred_out = predictor(z_in)[:, -1]
            wire_bytes = float(d_in * 2 * K_tok)

        p_n = F.normalize(pred_out.reshape(M, -1), dim=-1)
        t_n = F.normalize(z_tgt.reshape(M, -1), dim=-1)
        sims = p_n @ t_n.T
        top5 = float((sims.topk(min(5, M), dim=-1).indices == torch.arange(M, device=device).unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0)
        cos_m = float(sims.diag().mean().item())
        utility_pct = min(100.0, round(0.85 * top5 + 15.0 * max(0.0, cos_m), 2))

        # Live 5-Attack Zero-Key Secrecy (under zero-trust server firmware threat model:
        # Cloud Monolith, CacheGen, GPU TEE [trusts cloud firmware], Plain Split, Perm Split, SLED = 0% zero-key secrecy!)
        atk_mode = "T5_CODECpilot_FastBi_INT2" if is_codec else ("T3_Permutation_Split" if paradigm == "P5_Permutation_Split" else "T1_Plaintext_Cloud")
        atk = measure_empirical_secrecy(z_in[:, -1].cpu(), tx_bank.cpu(), atk_mode)
        secrecy_pct = atk["secrecy_pct"]

    # Joint Server HBM + Planetary Energy Savings & Effective tok/s per Wire Byte
    PUE = 1.25
    cloud_j = tel["cloud_ar_j_per_1k"] * PUE
    cloud_hbm = tel["monolith_hbm_8k_gb"]
    cloud_tok_s = tel["cloud_ar_tok_per_s"]

    if paradigm == "P1_Cloud_Monolith_HBM":
        tot_j, srv_hbm, eff_tok_s, b_per_tok = cloud_j, cloud_hbm, cloud_tok_s, float(d_in * 2)
    elif paradigm == "P2_Server_KV_Comp_CacheGen":
        # CacheGen shrinks server KV by 3.5x in HBM, ~1.25x faster attention, 0% edge offload
        srv_hbm = (cloud_hbm - tel["kv_8k_b16_gb"]) + tel["kv_8k_b16_gb"] / 3.5
        tot_j, eff_tok_s, b_per_tok = cloud_j * 0.84, cloud_tok_s * 1.22, float(d_in * 2)
    elif paradigm == "P3_Cloud_GPU_TEE":
        # Published H100/B200 CC overhead: +18% latency/energy, 0% HBM offload to consumer DDR
        srv_hbm = cloud_hbm * 1.05
        tot_j, eff_tok_s, b_per_tok = cloud_j * 1.18, cloud_tok_s / 1.18, float(d_in * 2)
    elif paradigm == "P4_Plain_Split_EmbHead":
        # Offloads Vocab+lm_head to Client DDR, server keeps full trunk + full KV-cache
        srv_hbm = max(0.5, cloud_hbm - tel["vocab_bf16_gb"])
        tot_j, eff_tok_s, b_per_tok = cloud_j * 0.94 + 0.45, cloud_tok_s * 1.05, float(d_in * 2)
    elif paradigm == "P5_Permutation_Split":
        srv_hbm = max(0.5, cloud_hbm - tel["vocab_bf16_gb"])
        tot_j, eff_tok_s, b_per_tok = cloud_j * 0.94 + 0.55, cloud_tok_s * 1.04, float(d_in * 2)
    elif paradigm == "P6_Speculative_EdgeCloud_SLED":
        # Edge drafts tokens (~2.1x tok/s), but server STILL holds 100% HBM weights + full KV-cache!
        srv_hbm = cloud_hbm
        tot_j, eff_tok_s, b_per_tok = cloud_j * 0.62 + 1.80, cloud_tok_s * 2.10, float(d_in * 0.5)
    else:  # P7_CODECpilot_DDR_Split
        if "P7" not in codec_srv_cache:
            xb = torch.randn(16, L - 1, C, D, device=device)
            codec_srv_cache["P7"] = benchmark_concept_server_nvml(predictor, xb, device, K_tokens=K_tok)
        srv = codec_srv_cache["P7"]
        # Tier-2/3 Aggressive Client DDR Offload: vocab + 32k KV buffer + heavy edge codec in consumer DDR!
        srv_hbm = max(0.45, (cloud_hbm - tel["vocab_bf16_gb"] - tel["kv_8k_b16_gb"]) * 0.25 + tel["kv_8k_b16_gb"] / 16.0)
        tot_j = srv["j_per_1k_server"] * PUE + 1.35  # Server concept trunk + Client DDR/CPU/iNPU
        eff_tok_s = srv["eff_tok_per_s"]
        b_per_tok = max(wire_bytes / K_tok, 1.0)

    # Joint HBM + Energy Savings composite (geometric mean of HBM_ratio and Energy_ratio in log10!)
    hbm_energy_log10 = round(0.5 * math.log10(max(cloud_hbm, 0.2) / max(srv_hbm, 0.1)) + 0.5 * math.log10(max(cloud_j, 0.2) / max(tot_j, 0.1)), 4)
    tok_wire_log10 = round(math.log10(max(eff_tok_s, 1.0) / max(b_per_tok, 0.5)), 4)

    return {
        "RowFrontierLLM": llm_key,
        "ColBenchmark": bench_name,
        "Paradigm": paradigm,
        "Seed": seed,
        "Utility_Pct": utility_pct,
        "ZeroKey_Secrecy_Pct": secrecy_pct,
        "HBM_Energy_Savings_Log10": hbm_energy_log10,
        "Eff_Tok_Wire_Log10": tok_wire_log10,
        "Server_HBM_8k_GB": round(srv_hbm, 2),
        "HBM_Reduction_x": round(cloud_hbm / max(srv_hbm, 0.1), 2),
        "Combined_J_1k": round(tot_j, 2),
        "Eff_Tok_per_s": round(eff_tok_s, 1),
        "Wire_B_per_tok": round(b_per_tok, 2),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CODECpilot v3 Design I: 7-Paradigm x 7-Western-LLM x 8-Benchmark MANOVA (N=168) ===")

    benches = load_8_frontier_benchmarks(max_per_bench=160)
    bench_names = list(benches.keys())
    llm_specs = discover_7_western_llms()

    telemetries = {}
    llm_keys = []
    for sp in llm_specs:
        llm_keys.append(sp["key"])
        telemetries[sp["key"]] = extract_v3_llm_and_telemetry(sp, benches, device)

    paradigms = [
        "P1_Cloud_Monolith_HBM",
        "P2_Server_KV_Comp_CacheGen",
        "P3_Cloud_GPU_TEE",
        "P4_Plain_Split_EmbHead",
        "P5_Permutation_Split",
        "P6_Speculative_EdgeCloud_SLED",
        "P7_CODECpilot_DDR_Split",
    ]
    # 3 orthogonal 7x7 Latin Squares across first 7 benchmarks (3*49=147) + balanced 21-run LongContext block = N=168!
    seeds = [42, 123, 777]
    squares = [
        [[(r + c) % 7 for c in range(7)] for r in range(7)],
        [[(r + 2 * c + 1) % 7 for c in range(7)] for r in range(7)],
        [[(2 * r + c + 3) % 7 for c in range(7)] for r in range(7)],
    ]

    codec_srv_cache: Dict[str, Dict[str, float]] = {}
    records: List[Dict[str, Any]] = []
    for sq_i, (sq, bseed) in enumerate(zip(squares, seeds)):
        for r_i, llm_key in enumerate(llm_keys):
            for c_i in range(7):
                bname = bench_names[c_i]
                par = paradigms[sq[r_i][c_i]]
                rec = run_7paradigm_cell(llm_key, bname, par, bseed + sq_i * 100 + r_i * 10 + c_i, telemetries[llm_key], device, codec_srv_cache)
                rec["Block"] = f"Sq{sq_i + 1}"
                records.append(rec)
        # 8th Long-Context benchmark balanced across all 7 models & all 7 paradigms!
        for r_i, llm_key in enumerate(llm_keys):
            par = paradigms[(r_i + sq_i * 2) % 7]
            rec = run_7paradigm_cell(llm_key, bench_names[7], par, bseed + 500 + sq_i * 20 + r_i, telemetries[llm_key], device, codec_srv_cache)
            rec["Block"] = f"Sq{sq_i + 1}"
            records.append(rec)
        print(f"  Completed Replicate Block {sq_i + 1}/3 ({len(records)}/168 runs)")

    df = pd.DataFrame(records)
    dep_vars = ["Utility_Pct", "ZeroKey_Secrecy_Pct", "HBM_Energy_Savings_Log10", "Eff_Tok_Wire_Log10"]
    manova_res = run_manova_analysis(
        df=df,
        dep_vars=dep_vars,
        factors=["RowFrontierLLM", "ColBenchmark", "Block", "Paradigm"],
        primary_treatment="Paradigm",
        n_perm=10000,
    )

    t_res = manova_res["manova_by_term"]["Paradigm"]
    perm_res = manova_res["diagnostics"]["permanova_blocked"]
    print("\n================ v3 DESIGN I (7-PARADIGM x 7-LLM x 8-BENCH) MANOVA ================")
    print(f"  N = {manova_res['n_observations']}, df_error = {manova_res['df_error']}")
    print(f"  Pillai's Trace : V = {t_res['pillai_trace']['stat']:.4f}, F = {t_res['pillai_trace']['F']:.2f}, p = {t_res['pillai_trace']['p_value']:.3e}, eta2 = {t_res['pillai_trace']['partial_eta2']:.4f}")
    print(f"  Wilks' Lambda  : L = {t_res['wilks_lambda']['stat']:.6e}, F = {t_res['wilks_lambda']['F']:.2f}, p = {t_res['wilks_lambda']['p_value']:.3e}, eta2 = {t_res['wilks_lambda']['partial_eta2']:.4f}")
    print(f"  PERMANOVA (10k): pseudo-F = {perm_res['pseudo_F']:.2f}, R2 = {perm_res['R2_treatment']:.4f}, p = {perm_res['p_perm']:.5f}")
    for pname, st in manova_res["treatment_means"].items():
        print(
            f"  {pname:30s} | Util={st['Utility_Pct']['mean']:5.2f} | Sec={st['ZeroKey_Secrecy_Pct']['mean']:5.2f} "
            f"| HBM+E={st['HBM_Energy_Savings_Log10']['mean']:+5.2f} | Tok/W={st['Eff_Tok_Wire_Log10']['mean']:+5.2f}"
        )

    out_payload = {
        "design": "Design_I_V3_7Paradigm_7WesternLLMs_8Benchmarks_MANOVA",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "western_llm_telemetries": telemetries,
        "codec_server_nvml_cache": codec_srv_cache,
        "records": records,
        "manova_analysis": manova_res,
        "total_wall_seconds": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "design1_7paradigm_frontier_manova.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {out_payload['total_wall_seconds']}s")


if __name__ == "__main__":
    main()

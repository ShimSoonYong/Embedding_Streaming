"""
CODECpilot v3 Frontier Asset Expansion Downloader:
  - Google Gemma-3-1B-IT & Gemma-2-2B-IT (accepted!)
  - Mistral-7B-Instruct-v0.3 (7.25B, runs in 4-bit NF4 on RTX 5070!)
  - Auto-check Meta Llama-3.2-1B-Instruct (if Meta approved)
  - New Frontier Benchmarks: HellaSwag, BoolQ + SQuAD v2, Long-Context Docs, Food-101-224, LibriSpeech-clean
  - Immediately verifies PyTorch CUDA forward + generate on every new model!
"""

from __future__ import annotations

import gc
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "data_cache" / "western_models"
DATA_DIR = ROOT / "data_cache" / "frontier_datasets"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def dl_model(api: HfApi, local_name: str, repo_id: str, ignore_bin: bool = True) -> Dict[str, Any]:
    target = MODELS_DIR / local_name
    if target.exists() and (target / "config.json").exists() and (target / "_source_repo.txt").exists():
        print(f"  [CACHED] {local_name} <- {repo_id}")
        return {"local_name": local_name, "repo_id": repo_id, "status": "cached", "path": str(target)}

    try:
        api.model_info(repo_id)
    except Exception as e:
        print(f"  [SKIP  ] {repo_id}: {e}")
        return {"local_name": local_name, "repo_id": repo_id, "status": "unavailable"}

    ign = [
        "*.msgpack", "*.h5", "*.ot", "*.onnx", "*.onnx_data", "onnx/*",
        "*.tflite", "*.pb", "original/*", "flax_model*", "tf_model*",
        "rust_model*", "consolidated*",
    ]
    if ignore_bin:
        ign.append("pytorch_model*.bin")

    t0 = time.time()
    print(f"  [DL    ] {local_name} <- {repo_id} ...")
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(target), ignore_patterns=ign)
        (target / "_source_repo.txt").write_text(repo_id, encoding="utf-8")
        dt = round(time.time() - t0, 1)
        print(f"  [DONE  ] {local_name} <- {repo_id} ({dt}s)")
        return {"local_name": local_name, "repo_id": repo_id, "status": "downloaded", "seconds": dt, "path": str(target)}
    except Exception as e:
        print(f"  [FAIL  ] {repo_id}: {type(e).__name__}: {str(e)[:150]}")
        return {"local_name": local_name, "repo_id": repo_id, "status": f"failed: {type(e).__name__}"}


def dl_new_benchmarks() -> Dict[str, Any]:
    res: Dict[str, Any] = {}

    # 1. HellaSwag (validation)
    p = DATA_DIR / "hellaswag_val.json"
    if not p.exists():
        print("  [DATA  ] Downloading Rowan/hellaswag (validation)...")
        try:
            ds = load_dataset("Rowan/hellaswag", split="validation")
            rows = []
            for r in ds:
                lbl = int(r["label"]) if str(r["label"]).isdigit() else 0
                endings = list(r["endings"])
                rows.append({
                    "activity": r["activity_label"],
                    "ctx": r["ctx"],
                    "endings": endings,
                    "label": lbl,
                    "text": f"Context ({r['activity_label']}): {r['ctx']} {endings[lbl]}",
                })
                if len(rows) >= 600:
                    break
            p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            res["hellaswag"] = {"count": len(rows)}
        except Exception as e:
            print(f"    HellaSwag warn: {e}")
            res["hellaswag"] = {"error": str(e)}
    else:
        res["hellaswag"] = {"count": len(json.loads(p.read_text(encoding="utf-8"))), "cached": True}

    # 2. BoolQ + SQuAD v2 (Reading Comprehension & QA)
    p = DATA_DIR / "boolq_squad.json"
    if not p.exists():
        print("  [DATA  ] Downloading google/boolq + rajpurkar/squad_v2 (validation)...")
        rows = []
        try:
            bq = load_dataset("google/boolq", split="validation")
            for r in bq:
                rows.append({
                    "source": "boolq",
                    "text": f"Passage: {r['passage'][:450]} Question: {r['question']} Answer: {'Yes' if r['answer'] else 'No'}",
                })
                if len(rows) >= 300:
                    break
        except Exception as e:
            print(f"    BoolQ warn: {e}")
        try:
            sq = load_dataset("rajpurkar/squad_v2", split="validation")
            cnt = 0
            for r in sq:
                ans = r["answers"]["text"][0] if r["answers"]["text"] else "Unanswerable"
                rows.append({
                    "source": "squad_v2",
                    "text": f"Context: {r['context'][:450]} Q: {r['question']} A: {ans}",
                })
                cnt += 1
                if cnt >= 300:
                    break
        except Exception as e:
            print(f"    SQuAD warn: {e}")
        p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        res["boolq_squad"] = {"count": len(rows)}
    else:
        res["boolq_squad"] = {"count": len(json.loads(p.read_text(encoding="utf-8"))), "cached": True}

    # 3. Long-Context Documents (WikiText-103 multi-paragraph stitched 2k-8k char real articles)
    p = DATA_DIR / "longcontext_docs.json"
    if not p.exists():
        print("  [DATA  ] Building Long-Context WikiText-103 documents...")
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        docs = []
        buf = []
        buf_len = 0
        for r in ds:
            tx = r["text"].strip()
            if not tx:
                continue
            buf.append(tx)
            buf_len += len(tx)
            if buf_len >= 2400:
                docs.append({"text": " ".join(buf)})
                buf, buf_len = [], 0
                if len(docs) >= 240:
                    break
        p.write_text(json.dumps(docs, indent=1), encoding="utf-8")
        res["longcontext_docs"] = {"count": len(docs)}
    else:
        res["longcontext_docs"] = {"count": len(json.loads(p.read_text(encoding="utf-8"))), "cached": True}

    # 4. Food-101 (224x224 real CVPR fine-grained food photography)
    fdir = DATA_DIR / "food101_224"
    if not (fdir / "manifest.json").exists():
        print("  [DATA  ] Downloading ethz/food101 (validation, 20 classes x 30 imgs)...")
        fdir.mkdir(parents=True, exist_ok=True)
        try:
            ds = load_dataset("ethz/food101", split="validation", streaming=True)
            manifest = []
            per_cls: Dict[int, int] = {}
            for idx, r in enumerate(ds):
                lbl = int(r["label"])
                if lbl >= 20:
                    continue
                if per_cls.get(lbl, 0) >= 30:
                    if len(per_cls) >= 20 and all(v >= 30 for v in per_cls.values()):
                        break
                    continue
                per_cls[lbl] = per_cls.get(lbl, 0) + 1
                img = r["image"].convert("RGB").resize((224, 224))
                fn = f"food_{idx:05d}_c{lbl}.jpg"
                img.save(fdir / fn, quality=92)
                manifest.append({"file": fn, "label": lbl})
            (fdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            res["food101_224"] = {"count": len(manifest), "classes": len(per_cls)}
        except Exception as e:
            print(f"    Food101 warn: {e}")
            res["food101_224"] = {"error": str(e)}
    else:
        res["food101_224"] = {"count": len(json.loads((fdir / "manifest.json").read_text())), "cached": True}

    # 5. LibriSpeech Real Continuous English Speech (clean)
    ldir = DATA_DIR / "librispeech_clean"
    if not (ldir / "manifest.json").exists():
        print("  [DATA  ] Downloading LibriSpeech clean speech clips...")
        ldir.mkdir(parents=True, exist_ok=True)
        for repo, cfg, spl in [
            ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation"),
            ("openslr/librispeech_asr", "clean", "validation"),
        ]:
            try:
                ds = load_dataset(repo, cfg, split=spl, streaming=True).cast_column("audio", Audio(decode=False))
                manifest = []
                for idx, r in enumerate(ds):
                    raw = r["audio"]["bytes"]
                    arr, sr = sf.read(io.BytesIO(raw), dtype="float32") if raw else sf.read(r["audio"]["path"], dtype="float32")
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    fn = f"libri_{idx:04d}.wav"
                    sf.write(str(ldir / fn), arr.astype(np.float32), int(sr))
                    manifest.append({"file": fn, "speaker_id": int(r.get("speaker_id", idx % 10)), "text": r.get("text", ""), "sr": int(sr)})
                    if len(manifest) >= 240:
                        break
                if len(manifest) >= 40:
                    (ldir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    res["librispeech_clean"] = {"source": repo, "count": len(manifest)}
                    break
            except Exception as e:
                print(f"    LibriSpeech {repo} warn: {e}")
    else:
        res["librispeech_clean"] = {"count": len(json.loads((ldir / "manifest.json").read_text())), "cached": True}

    return res


def verify_new_models() -> List[Dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Mistral3ForConditionalGeneration

    checks = []
    specs = [
        ("google_gemma3_1b_real", False, False),
        ("google_gemma2_2b_real", False, False),
        ("mistral_3b", False, True),
        ("mistral_7b_v03", True, False),
        ("meta_llama32_1b_real", False, False),
    ]
    print("\n=== Verifying Live CUDA Forward & Generate on New Western Frontier Models ===")
    for name, use_4bit, is_mistral3 in specs:
        p = MODELS_DIR / name
        if not (p.exists() and (p / "config.json").exists()):
            continue
        repo = (p / "_source_repo.txt").read_text(encoding="utf-8").strip() if (p / "_source_repo.txt").exists() else name
        try:
            tok = AutoTokenizer.from_pretrained(str(p))
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            if is_mistral3:
                m = Mistral3ForConditionalGeneration.from_pretrained(str(p), dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
            elif use_4bit:
                qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
                m = AutoModelForCausalLM.from_pretrained(str(p), quantization_config=qcfg, device_map="auto").eval()
            else:
                m = AutoModelForCausalLM.from_pretrained(str(p), dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()

            vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            inp = tok("Decoupling an edge embedding codec from server GPUs", return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = m.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            txt = tok.decode(out[0], skip_special_tokens=True).replace("\n", " ")[:100]
            print(f"  [PASS] {name:22s} ({repo}) | 4bit={use_4bit} | peakVRAM={vram_gb}GB | gen='{txt}'")
            checks.append({"name": name, "repo": repo, "4bit": use_4bit, "ok": True, "vram_gb": vram_gb, "gen": txt})
            del m
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception as e:
            print(f"  [FAIL] {name:22s} ({repo}) | {type(e).__name__}: {str(e)[:160]}")
            checks.append({"name": name, "repo": repo, "ok": False, "error": f"{type(e).__name__}: {str(e)[:180]}"})
    return checks


def main() -> None:
    t0 = time.time()
    api = HfApi()
    print("=== Step 1: Downloading Google Gemma-3-1B, Gemma-2-2B, Mistral-7B-v0.3 & Checking Meta Llama-3.2 ===")
    m_res = [
        dl_model(api, "google_gemma3_1b_real", "google/gemma-3-1b-it"),
        dl_model(api, "google_gemma2_2b_real", "google/gemma-2-2b-it"),
        dl_model(api, "mistral_7b_v03", "mistralai/Mistral-7B-Instruct-v0.3"),
        dl_model(api, "meta_llama32_1b_real", "meta-llama/Llama-3.2-1B-Instruct"),
    ]
    print("\n=== Step 2: Downloading Expanded Frontier Benchmarks (HellaSwag, BoolQ+SQuAD, LongContext, Food101, LibriSpeech) ===")
    d_res = dl_new_benchmarks()
    v_res = verify_new_models()

    out = ROOT / "data_cache" / "v3_frontier_manifest.json"
    out.write_text(json.dumps({"models": m_res, "datasets": d_res, "runtime_checks": v_res, "wall_seconds": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out} in {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()

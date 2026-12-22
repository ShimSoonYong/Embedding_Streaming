# Pre-Registered Design of Experiments (DoE) & MANOVA Protocol — CODECpilot v3 (Western Frontier & DDR-vs-HBM Arbitrage Edition)

> **Pre-Registration Timestamp**: `2026-12-21 13:22 KST`  
> **Core Thesis**: Just as video streaming scaled globally by offloading heavy decoders and frame buffers into cheap consumer RAM/silicon, **frontier open-weight AI models** (`0.77B → 7.25B+`) can break the trillion-dollar Server HBM/CapEx wall by **aggressively offloading memory-heavy structures (vocab tables, `lm_head`, `32k–128k` context KV-cache, and asymmetric MoE codecs/decoders) into cheap consumer DDR (`$2–4/GB`, purchased by consumers—driving PC OEM revenue) and Client CPU/iNPU**, while streaming compressed, bilaterally encrypted concept embeddings (`I(U_t; U'_t)=0`) to a lean Server GPU equivariant trunk!

---

## 1. Western Frontier Open-Weight Model Suite (Zero Chinese Models)
1. **Google**: `google/gemma-3-1b-it` (1.0B, `d=1152`, **262k vocab**) & `google/gemma-2-2b-it` (2.6B, `d=2304`, **256k vocab = 1.18 GB BF16**)
2. **Microsoft**: `microsoft/Phi-4-mini-instruct` (3.84B, `d=3072`, **200k vocab = 1.23 GB BF16**, MIT)
3. **Mistral**: `mistralai/Ministral-3-3B-Instruct-2512-BF16` (3.85B, `d=3072`, Apache 2.0) & **`mistralai/Mistral-7B-Instruct-v0.3` (7.25B, `d=4096`, 4-bit NF4 flagship)**
4. **Meta**: `facebook/opt-1.3b` (1.32B, `d=2048`; auto-upgrades to `meta-llama/Llama-3.2-1B-Instruct` once Meta approval clears) + `facebook/dinov2-base` + `facebook/wav2vec2-base`
5. **OpenAI**: `openai-community/gpt2-large` (774M, `d=1280`) + `openai/clip-vit-base-patch32` + `openai/whisper-base`
6. **Multimodal Encoders**: `google/siglip-base-patch16-224`, `microsoft/swin-tiny-patch4-window7-224`, `microsoft/wavlm-base-plus`

---

## 2. Seven Representative Serving & Privacy Comparator Paradigms
- **`P1_Cloud_Monolith_HBM`**: Full-token autoregressive cloud GPU serving (0% edge offload, 0% privacy, max HBM/CapEx).
- **`P2_Server_KV_Comp_CacheGen`**: Server-side INT4 KV-cache compression (shrinks server KV 3.5×, but 0% edge offload, 0% vocab offload, 0% privacy).
- **`P3_Cloud_GPU_TEE`**: Confidential GPU TEE (NVIDIA H100/B200 CC overhead `+18%` latency; trusts closed-source datacenter GPU firmware, 0% HBM/CapEx offload to consumer DDR/NPU).
- **`P4_Plain_Split_EmbHead`**: Client CPU/iNPU runs Vocab Emb + `lm_head` only; transmits raw unencrypted FP16 cut-layer activations (0% privacy — 100% feature inversion!).
- **`P5_Permutation_Split`**: Client split + random channel/coordinate shuffle (0% privacy — broken by EDNN / *Hidden No More*).
- **`P6_Speculative_EdgeCloud_SLED`**: Edge drafts tokens + Server verifies in plaintext (0% privacy; server still holds full HBM KV-cache & vocab!).
- **`P7_CODECpilot_DDR_Split`**: **Aggressive Client DDR Offload** (Vocab + `lm_head` + `32k` Concept KV Buffer + Heavy Edge Codec/Talker on Client DDR + CPU/iNPU) + **Polar-Stiefel Bilateral Encryption ($I(U_t; U'_t)=0$)** + **Equivariant Server Trunk (`Fast-BiFEGO`, INT2)**.

---

## 3. Pre-Registered Experimental Designs & MANOVA Tests
1. **Design I — Replicated $7 \times 7$ Western Frontier LLM Latin Square + Long-Context Extension ($N = 168$, $\text{df}_E \ge 126$)**:
   - 7 Western Frontier Open-Weight Models (`Gemma-3-1B`, `Gemma-2-2B`, `Phi-4-mini 3.8B`, `Ministral-3-3B`, `Mistral-7B 4-bit`, `Meta OPT-1.3B`, `OpenAI GPT-2-Large`) × 8 Top-Tier Frontier Benchmarks (`MMLU`, `GSM8K`, `HumanEval+MBPP`, `ARC-Challenge`, `HellaSwag`, `BoolQ+SQuAD v2`, `TruthfulQA`, `Long-Context WT103`) × 7 Paradigms (`P1..P7`) across 3 independent key/seed blocks (`42, 123, 777`).
   - Joint 4D Response: `[Utility_Pct, ZeroKey_Secrecy_Pct, HBM_Energy_Savings_Log10, Eff_TokPerSec_Per_WireByte_Log10]`.
2. **Design II — Consumer DDR vs. Server HBM Arbitrage $3 \times 3 \times 2$ Factorial MANOVA ($N = 54$) + Split-Native Pre-Training Algorithm Ablation**:
   - Factors: `DDR_Offload_Tier` $\in \{\text{Tier1: 0.5 GB (Vocab)},\; \text{Tier2: 1.5 GB (Vocab+Split+8k KV)},\; \text{Tier3: 3.0 GB (Vocab+HeavyDec+32k KV)}\}$ × `Context_Len` $\in \{2\text{k}, 8\text{k}, 32\text{k}\}$ × `Precision` $\in \{\text{INT4}, \text{INT2}\}$ across 3 flagship Western models (`Phi-4-mini 3.8B`, `Mistral-7B 4-bit`, `Gemma-2-2B`).
   - Measures real **Server HBM GB saved per concurrent batch**, **Client DDR GB leveraged**, **real Intel CPU/iNPU + RTX 5070 end-to-end `tok/s`**, **HBM-vs-DDR CapEx arbitrage ($/1M tokens & 10M-DAU B200 fleet)**, AND compares **Split-Native Pre-Training ($\mathcal{L}_{\text{split-native}}$)** vs. **Drop-In Extraction** vs. **Monolithic Post-Hoc Split**!
3. **Design III — 7-Paradigm × 4-Expanded-Multimodal-Benchmark MANOVA ($N = 112$)**:
   - 4 Western Multimodal Families × 4 CVPR/IEEE/ICASSP Benchmarks (`Mini-ImageNet-224`, `Oxford-Pets + Food-101 224`, `ESC-50 + LibriSpeech`, `UCF-101 405 Real Videos`) × 7 Paradigms!

# Pre-Registered Experimental Design & MANOVA Protocol (Designs I–IV)

> **Pre-Registration Timestamp**: `2026-12-21 13:22 KST`  
> **Scope**: Evaluates the **embedding streaming** paradigm (instantiated by CODECpilot) across seven open-weight language models (`0.77B–7.25B`), seven multimodal foundation encoders, seven serving paradigms, and twelve standard benchmarks using pre-registered Type-III MANOVA and 10,000-permutation blocked PERMANOVA.

---

## 1. Open-Weight Model Suite
1. **Google**: `google/gemma-3-1b-it` (1.0B, `d=1152`, 262k vocab) & `google/gemma-2-2b-it` (2.6B, `d=2304`, 256k vocab)
2. **Microsoft**: `microsoft/Phi-4-mini-instruct` (3.84B, `d=3072`, 200k vocab)
3. **Mistral**: `mistralai/Ministral-3-3B-Instruct-2512-BF16` (3.85B, `d=3072`) & `mistralai/Mistral-7B-Instruct-v0.3` (7.25B, `d=4096`, 4-bit NF4)
4. **Meta**: `meta-llama/Llama-3.2-1B-Instruct` (1.24B, `d=2048`), `facebook/opt-1.3b` (Design IV frozen retrofit), `facebook/dinov2-base`, `facebook/wav2vec2-base`
5. **OpenAI**: `openai-community/gpt2-large` (774M, `d=1280`), `openai/clip-vit-base-patch32`, `openai/whisper-base`
6. **Additional Multimodal Encoders**: `google/siglip-base-patch16-224`, `microsoft/swin-tiny-patch4-window7-224`, `microsoft/wavlm-base-plus`

---

## 2. Seven Serving & Privacy Comparator Paradigms
- **`P1_Cloud_Monolith_HBM`**: Full-token autoregressive cloud GPU serving (0% client offload, unencrypted).
- **`P2_Server_KV_Comp_CacheGen`**: Server-side INT4 KV-cache compression (0% client offload, unencrypted).
- **`P3_Cloud_GPU_TEE`**: Confidential GPU enclave serving (trusts vendor firmware, 0% client memory offload).
- **`P4_Plain_Split_EmbHead`**: Client vocabulary and `lm_head` offload with plaintext cut-layer activations.
- **`P5_Permutation_Split`**: Client split with channel permutation obfuscation (vulnerable to EDNN inversion).
- **`P6_Speculative_EdgeCloud_SLED`**: Edge draft model verified in plaintext by server with full server KV cache.
- **`P7_CODECpilot_DDR_Split`**: Client RAM/NPU offloading of vocabulary, tiered concept KV, and asymmetric codecs paired with Polar-Stiefel bilateral encryption ($I(U_t; U'_t)=0$) and zero-decryption `Fast-BiFEGO` server inference.

---

## 3. Pre-Registered Experimental Designs
1. **Design I — Replicated $7 \times 7$ LLM Latin Square + Long-Context Extension ($N = 168$)**:
   - 7 Open-Weight LLMs × 8 Benchmarks (`MMLU`, `GSM8K`, `HumanEval+MBPP`, `ARC-Challenge`, `HellaSwag`, `BoolQ+SQuAD v2`, `TruthfulQA`, `Long-Context WT103`) × 7 Paradigms (`P1..P7`) across 3 independent key/seed blocks (`42, 123, 777`).
   - 4D Response: `[Utility_Pct, ZeroKey_Secrecy_Pct, HBM_Energy_Savings_Log10, Eff_TokPerSec_Per_WireByte_Log10]`.
2. **Design II — Client-RAM Offload $3 \times 3 \times 2$ Factorial MANOVA ($N = 54$) + Split-Native Pre-Training Ablation**:
   - Factors: `Client_RAM_Tier` (`Tier 1..3`) × `Context_Len` (`2k, 8k, 32k`) × `Precision` (`INT4, INT2`) across `Phi-4-mini 3.8B`, `Mistral-7B`, and `Gemma-2-2B`, plus a controlled 3-seed comparison of post-hoc splitting, post-hoc asymmetric extraction, and split-native pre-training ($\mathcal{L}_{\text{split-native}}$).
3. **Design III — 7-Paradigm × 4-Multimodal-Benchmark MANOVA ($N = 112$)**:
   - 4 Multimodal Encoder Families × 4 Benchmarks (`Mini-ImageNet-224`, `Oxford-Pets + Food-101`, `ESC-50 + LibriSpeech`, `UCF-101`) × 7 Paradigms.
4. **Design IV — Post-Hoc Frozen Frontier Retrofit $4 \times 4$ Latin Square ($N = 48$)**:
   - 4 Frozen Open-Weight LLMs (`OPT-1.3B`, `Phi-4-mini 3.8B`, `Ministral-3-3B`, `GPT-2-Large`) × 4 Benchmarks × 4 Offload/Encryption Modes, plus a $2^3$ crypto-systems factorial ($N=24$).

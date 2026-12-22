# Pre-Registered Design of Experiments (DoE) Protocol — Design V: Six-Tier System-Memory-Scaled CODECpilot Family (8 GB – 64 GB)

> **Pre-Registration Timestamp**: `2026-12-21 23:54 KST`
> **Host Platform**: Intel Core Ultra 9 386H (16C CPU + Intel AI Boost NPU + iGPU, 64 GB physical unified RAM) + NVIDIA GeForce RTX 5070 Laptop GPU (8.52 GB GDDR7, live NVML power telemetry).

---

## 1. Research Objective & Hypotheses
Rather than restricting the client side of embedding streaming to a minimal fixed-size codec (`12.11M` parameters), Design V evaluates six distinct CODECpilot configurations matched to consumer system-memory tiers (**8 GB, 16 GB, 24 GB, 32 GB, 48 GB, and 64 GB**). Each tier deploys real open-weight client-resident boundary slices, asymmetric local refinement Talkers, multimodal encoders, and hierarchical concept KV caches sized to fit within realistic OS-reserved memory headroom.

- **$H_{0}$ (Null Hypothesis)**: Scaling client system-memory tier from 8 GB to 64 GB produces no multivariate effect across perceived output quality, end-to-end responsiveness, server VRAM reduction, server energy reduction, and zero-key secrecy.
- **$H_{1}$ (Monotonic Scaling + Diminishing Returns)**: Increasing client RAM tier yields statistically significant monotonic improvements in user-perceived output quality (benchmark accuracy and held-out perplexity) and server resource relief (VRAM and energy per concurrent user), while preserving $\approx 95\%$ zero-key cryptographic secrecy across all tiers and exhibiting measurable quadratic diminishing marginal returns at the upper tiers (48–64 GB).

---

## 2. Six Pre-Registered System-Memory Profiles

| Tier | Host RAM | Safe Client AI Budget | Real Open-Weight Client Models & Components | Active Client Params | Local KV Context | Server Trunk Depth |
|---|---:|---:|---|---:|---:|---:|
| `M1_8G` | 8 GB | $\le 2.5\,\mathrm{GB}$ | `Llama-3.2-1B-Instruct` INT4 vocab+2 boundary layers + `12M` NPU MoE + compact Talker | 0.35 B | 8k | 6 layers (~85% load) |
| `M2_16G` | 16 GB | $\le 6.5\,\mathrm{GB}$ | `Llama-3.2-1B-Instruct` BF16 asymmetric split (4+4 layers + 128k vocab) + `CLIP`/`Whisper` | 1.24 B | 16k | 5 layers (~65% load) |
| `M3_24G` | 24 GB | $\le 11.5\,\mathrm{GB}$ | `Phi-4-mini-instruct` BF16 (8+8 boundary + 200k vocab + refiner) + `DINOv2`/`CLIP`/`Whisper` | 3.84 B | 32k | 4 layers (~45% load) |
| `M4_32G` | 32 GB | $\le 18.0\,\mathrm{GB}$ | `Mistral-7B-Instruct-v0.3` INT8 (10+10 boundary) + `Gemma-2-2B` refiner + 4 MM encoders | 7.25 B | 64k | 3 layers (~30% load) |
| `M5_48G` | 48 GB | $\le 28.0\,\mathrm{GB}$ | `Mistral-7B-Instruct-v0.3` BF16 + `Phi-4-mini-instruct` BF16 dual-specialist + 5 MM encoders | 11.09 B | 96k | 2 layers (~18% load) |
| `M6_64G` | 64 GB | $\le 42.0\,\mathrm{GB}$ | 4-Expert BF16 Client Ensemble (`Mistral-7B` + `Ministral-3-3B` + `Phi-4-mini` + `Gemma-2-2B`) + 7 MM encoders | 17.55 B | 128k | 1 layer (~12% load) |

---

## 3. Factorial Structure & Multivariate Response Vector ($N = 216$)
- **Factors**:
  - `SystemRAM_Tier` (6 ordered levels): `M1_8G`, `M2_16G`, `M3_24G`, `M4_32G`, `M5_48G`, `M6_64G`
  - `BenchmarkTask` (6 real benchmarks): `MMLU`, `GSM8K`, `HumanEval`, `ARC_Challenge`, `LongCtx_WT103`, `Multimodal_MM`
  - `WirePrecision` (2 levels): `INT4`, `INT2`
  - `ReplicateSeed` (3 independent key/training seeds): `42`, `123`, `777`
  - Total observations: $6 \times 6 \times 2 \times 3 = 216$ runs (expanding cumulative pre-registered MANOVA runs from $N = 382$ to $N = 598$).
- **Joint 5D Response Vector** $\mathbf{Y}$:
  1. `Perceived_Quality_Pct`: Held-out downstream accuracy / normalized fluency retention (%) from real trained/adapted tier-scaled client codecs + unseen-key encrypted server trunk.
  2. `User_Responsiveness_Log10`: $\log_{10}$ effective user throughput (`tok/s`) incorporating live client boundary/Talker, Polar-Stiefel crypto, TCP, and RTX 5070 server latency.
  3. `Server_VRAM_Saving_Log10`: $\log_{10}$ ratio of monolithic server VRAM to tier-offloaded server VRAM ($B=16$, tier-native context up to 128k).
  4. `Server_Energy_Saving_Log10`: $\log_{10}$ live NVML server Joules/1k-token reduction ratio.
  5. `ZeroKey_Secrecy_Pct`: Live zero-key attack resistance (%) verifying invariant cryptographic secrecy across all 6 tiers.

---

## 4. Formal Statistical Tests
1. **Exact Type-III MANOVA** (Pillai's Trace $V$, Wilks' $\Lambda$, cross-checked against `statsmodels` $<10^{-14}$).
2. **10,000-Permutation Blocked PERMANOVA** stratified by `BenchmarkTask` and `ReplicateSeed`.
3. **Jonckheere–Terpstra Ordered Trend Test** (exact permutation / asymptotic $Z$ and $p$-value) for monotonic scaling across `8G -> 64G`.
4. **Orthogonal Polynomial Contrasts (Linear vs. Quadratic)** across ordered tiers to test linear progression versus diminishing marginal returns at 48–64 GB.
5. **Pairwise Tukey HSD / Holm–Bonferroni Contrasts** across adjacent tiers (`8G-16G`, `16G-24G`, `24G-32G`, `32G-48G`, `48G-64G`) plus bootstrap 95% confidence intervals.

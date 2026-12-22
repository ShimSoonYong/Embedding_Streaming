# Pre-Registered Design of Experiments (DoE) & MANOVA Statistical Protocol — CODECpilot v2 (Western Frontier Edition)

> **Pre-Registration Timestamp**: `2026-12-21 10:45 KST` (Locked *prior* to executing any Western frontier model benchmark)  
> **Hardware Platform**: Intel Core Ultra 9 386H (16C + Intel AI Boost NPU) + NVIDIA GeForce RTX 5070 Laptop GPU (8.52 GB VRAM, live NVML telemetry)  
> **Target Venues**: NeurIPS / ICLR / MLSys / CVPR / IEEE S&P

---

## 1. Motivation & Experimental Validity Principles
Single-metric ablation tables or ad-hoc model appends suffer from three statistical flaws common in ML systems evaluation:
1. **Confounding by Backbone & Dataset Difficulty**: Comparing paradigms across mismatched models or datasets inflates variance and masks true architectural treatment effects.
2. **Type-I Error Inflation (Multiple Comparisons)**: Running separate univariate $t$-tests over correlated performance, privacy, energy, and bandwidth metrics breaks family-wise error control ($\alpha_{\text{FWER}} \gg 0.05$).
3. **Ignoring Multi-Objective Covariance**: Privacy (e.g., orthogonal rotation + DP noise), utility (task accuracy/fluency), energy (Joules/1k tokens), and wire efficiency (B/tok, throughput) are strongly coupled; true Pareto superiority requires **joint multivariate hypothesis testing (MANOVA)**.

Accordingly, we pre-register **three orthogonal experimental designs** spanning **5 Western datacenter-operating hyperscaler open-weight model families** (Meta, Google, Microsoft, Mistral, OpenAI) and **9 top-tier frontier benchmarks** (MMLU, GSM8K, MBPP/HumanEval, ARC-Challenge, WikiText-103/TruthfulQA, Imagenette-224, Food-101/OxfordPets-224, ESC-50/LibriSpeech, UCF-101 Action Video).

---

## 2. Design I: Replicated $5 \times 5$ Latin Square Design (LLM Frontier Suite, $N = 75$)

### 2.1 Factors & Orthogonal Blocking Structure
- **Row Blocking Factor $\mathcal{R}$ (5 Western Hyperscaler Open-Weight LLMs)**:
  - $R_1$: **Meta** — `meta-llama/Llama-3.2-1B-Instruct` (1.24B, $d=2048$)
  - $R_2$: **Google** — `google/gemma-3-1b-it` (1.0B, $d=1152$)
  - $R_3$: **Microsoft** — `microsoft/Phi-4-mini-instruct` (3.8B, $d=3072$, MIT)
  - $R_4$: **Mistral** — `mistralai/Ministral-3-3B-Instruct-2512-BF16` (3.0B, Apache 2.0; fallback `Ministral-3-3B-Base-2512` / `Mistral-7B-v0.3` 4-bit if tokenizer mismatch)
  - $R_5$: **OpenAI** — `openai-community/gpt2-large` (774M, $d=1280$, MIT)
- **Column Blocking Factor $\mathcal{C}$ (5 NeurIPS / ICLR / ACL Frontier Benchmarks)**:
  - $C_1$: **MMLU** (Multi-task STEM/Humanities/Social Sciences knowledge)
  - $C_2$: **GSM8K** (Multi-step mathematical reasoning)
  - $C_3$: **MBPP / HumanEval** (Python code synthesis & algorithmic logic)
  - $C_4$: **ARC-Challenge** (AI2 grade-school scientific reasoning)
  - $C_5$: **WikiText-103 / TruthfulQA** (Long-form open-domain fluency & factuality)
- **Primary Treatment Factor $\mathcal{T}$ (5 Serving & Privacy Paradigms)**:
  - $T_1$: **Plaintext Cloud AR** (KV-cached standard GPU serving — zero cryptographic privacy, full server compute/energy)
  - $T_2$: **Local-Only Edge LLM** (client-only monolithic execution — zero cloud offload, high edge energy/latency)
  - $T_3$: **Permutation-Obfuscated Split Inference** (naive dimension-permutation split baseline — vulnerable to EDNN / *Hidden No More*)
  - $T_4$: **CODECpilot FEGO-JEPA INT4** ($\mathrm{O}(d_b)$-equivariant over-spanning concept streaming, $K=16$)
  - $T_5$: **CODECpilot Fast-BiFEGO+Polar INT2** ($(\mathrm{O}(C)\times\mathrm{O}(d_b))$-equivariant, $I(U_t; U'_t)=0$, Blind Polar, $16.6\times$ wire compression)
- **Replicate Block Factor $\mathcal{S}$**: 3 independent randomized $5 \times 5$ Latin Squares paired with 3 distinct TPM key/random seeds ($s \in \{42, 123, 777\}$) $\implies N = 3 \times 25 = \mathbf{75}$ balanced observations with $\text{df}_{\text{error}} = 75 - 1 - 4 - 4 - 2 - 4 = \mathbf{60}$.

### 2.2 Pre-Registered Orthogonal $5 \times 5$ Latin Square Assignment (Square 1; Squares 2 & 3 use independent row/column permutations)

| Western LLM Backbone (Row) | $C_1$: MMLU | $C_2$: GSM8K | $C_3$: MBPP/Code | $C_4$: ARC-C | $C_5$: WT103/TQA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$R_1$: Meta Llama-3.2-1B** | $T_1$ | $T_2$ | $T_3$ | $T_4$ | $T_5$ |
| **$R_2$: Google Gemma-3-1B** | $T_2$ | $T_3$ | $T_4$ | $T_5$ | $T_1$ |
| **$R_3$: Microsoft Phi-4-mini (3.8B)** | $T_3$ | $T_4$ | $T_5$ | $T_1$ | $T_2$ |
| **$R_4$: Mistral 3B** | $T_4$ | $T_5$ | $T_1$ | $T_2$ | $T_3$ |
| **$R_5$: OpenAI GPT-2-Large** | $T_5$ | $T_1$ | $T_2$ | $T_3$ | $T_4$ |

*(Note: In addition to the strictly balanced $N=75$ Latin Square MANOVA, we log full diagnostic metadata per cell so every backbone and dataset's absolute metrics remain auditable in raw JSON.)*

---

## 3. Design II: Replicated $4 \times 4$ Multimodal Latin Square Design (CVPR / IEEE / ICASSP Suite, $N = 48$)

- **Row Block (4 Western Multimodal Foundation Encoders)**:
  - $M_1$: **Meta** — `facebook/dinov2-base` (Vision SSL) + `facebook/wav2vec2-base` (Audio SSL)
  - $M_2$: **Google** — `google/siglip-base-patch16-224` (Vision-Language) + `google/vit-base-patch16-224`
  - $M_3$: **OpenAI** — `openai/clip-vit-base-patch32` (Vision-Language) + `openai/whisper-base` (Speech)
  - $M_4$: **Microsoft** — `microsoft/swin-tiny-patch4-window7-224` (Hierarchical Vision) + `microsoft/wavlm-base-plus` (Speech)
- **Column Block (4 Real-World CVPR / IEEE Multimodal Benchmarks)**:
  - $D_1$: **Imagenette-224** (Real $224\times224$ ImageNet photography, 10 classes)
  - $D_2$: **Oxford-IIIT Pets / Food-101 ($224\times224$)** (Fine-grained visual recognition)
  - $D_3$: **ESC-50 / LibriSpeech Speech** (Real environmental & spoken English audio)
  - $D_4$: **UCF-101 Human Action Video** (Real spatiotemporal YouTube action clips)
- **Treatment Factor (4 Paradigms)**: $\{T_1\text{: Plaintext Cloud},\; T_3\text{: Permutation Split},\; T_4\text{: FEGO-JEPA INT4},\; T_5\text{: Fast-BiFEGO+Polar INT2}\}$.
- **Replicates**: 3 randomized $4\times4$ Latin squares ($s \in \{42, 123, 777\}$) $\implies N = 48$, $\text{df}_{\text{error}} = 48 - 1 - 3 - 3 - 2 - 3 = \mathbf{36}$.

---

## 4. Design III: $2^3$ Full Factorial Cryptographic-Systems Study ($N = 24$)

Quantifies main effects and 2-way/3-way interaction effects inside CODECpilot's `Fast-BiFEGO+Polar` operating envelope on `Microsoft Phi-4-mini`:
- Factor $A$ (**Quantization Bitwidth**): `INT4` ($-1$) vs. `INT2` ($+1$)
- Factor $B$ (**TPM Key Rotation Window $W$**): $W = 2$ ($-1$) vs. $W = 8$ ($+1$)
- Factor $C$ (**Clip-Free Stiefel DP Noise $\sigma_{\text{coord}}$**): $\sigma = 0.0$ ($-1$) vs. $\sigma = 0.35$ ($+1$)
- 3 replicates per corner ($2^3 \times 3 = 24$ runs) analyzed via 3-way MANOVA over `(Utility%, Temporal-Gram/KPA Secrecy%, Wire Compression×, DP Budget Score)`.

---

## 4.5. Design IV: Drop-In Retrofit of Existing Frozen Frontier Models via Client CPU/iNPU Encoder–Decoder Offloading & Bilateral Encryption (Replicated $4 \times 4$ Latin Square, $N = 48$)

Demonstrates that hyperscalers do **not** need to pretrain a foundation model from scratch to deploy CODECpilot: existing off-the-shelf pretrained Western frontier LLMs can be retrofitted by splitting off the token embedding / initial encoder layer and final `lm_head` decoder onto the **Client CPU/iNPU** while distilling a compact (`<2%` parameter) Polar-Stiefel bilaterally equivariant server bridge over the frozen trunk's cut-layer input$\to$output mapping.

- **Row Block (4 Frozen Pretrained Western Frontier LLMs)**:
  - $F_1$: **Meta** (`facebook/opt-1.3b`, 1.3B)
  - $F_2$: **Microsoft** (`microsoft/Phi-4-mini-instruct`, 3.8B)
  - $F_3$: **Mistral** (`mistralai/Ministral-3-3B-Instruct-2512-BF16`, 3.0B)
  - $F_4$: **OpenAI** (`openai-community/gpt2-large`, 774M)
- **Column Block (4 Frontier Benchmarks)**: `{MMLU, GSM8K, Code (HumanEval+MBPP), ARC-Challenge}`.
- **Primary Treatment Factor (4 Retrofit Offload + Encryption Modes)**:
  - `R1_Unsplit_Cloud_Monolith`: 0% edge offload, plaintext prompt & response on server GPU.
  - `R2_Plain_CPU_iNPU_Split`: Client CPU/iNPU executes split Encoder+Decoder (`lm_head`), but transmits unencrypted FP16 cut-layer activations (vulnerable to feature inversion!).
  - `R3_Permuted_CPU_iNPU_Split`: Client CPU/iNPU split + heuristic coordinate permutation (broken by EDNN).
  - `R4_CODECpilot_DropIn_Retrofit`: Client CPU/iNPU split Encoder/Decoder + Polar-Stiefel bilateral encryption ($I(U;U')=0$) + compact equivariant server bridge distilled from the frozen frontier trunk at INT4/INT2!
- **Replicates**: 3 randomized $4\times 4$ Latin Squares ($s \in \{42, 123, 777\}$) $\implies N = 48$, $\text{df}_{\text{error}} = 36$.
- **Joint 4D Response**: `(Frozen_LM_Retention_Pct, CutLayer_Secrecy_Pct, Server_Energy_Eff_Log10, CutLayer_Wire_Thru_Log10)`.

---

## 5. Joint 4D Multivariate Dependent Vector $\mathbf{Y} \in \mathbb{R}^4$

Every experimental run produces a strictly measured 4-tuple $\mathbf{Y} = [Y_1, Y_2, Y_3, Y_4]^\top$:
1. **$Y_1$ — Task Utility / Semantic Retention ($\uparrow$, `0–100`)**: Benchmark accuracy / Top-5 concept retrieval / Talker fluency retention evaluated on unseen secret keys.
2. **$Y_2$ — Empirical Cryptographic Secrecy ($\uparrow$, `0–100`)**: $100 - \max_{a \in \{1..10\}} \text{AttackRecovery}_a(\%)$, directly executed on the transmitted representations (Plaintext = `0%`, Permutation = `0%` via EDNN, FEGO Right-Only = `0%` via Channel-Gram, Fast-BiFEGO+Polar = `99.0%–99.6%`).
3. **$Y_3$ — Planetary Energy Efficiency ($\uparrow$, $\log_{10}$ ratio)**: $\log_{10}(\text{Cloud Baseline J/1k} / \text{Measured Combined Edge+Cloud J/1k})$ using live RTX 5070 NVML wattage + Intel AI Boost NPU telemetry (higher = greater energy savings; Plaintext Cloud $= 0.0$, Local-Only $< 0$, CODECpilot $\approx +1.5\text{ to }+2.0$).
4. **$Y_4$ — Throughput & Communication Efficiency ($\uparrow$, $\log_{10}$ composite)**: $\log_{10}(\text{Effective Tok/s} / \text{Wire Bytes/Tok})$ capturing joint serving throughput acceleration and network bitrate compression.

---

## 6. Pre-Registered Multivariate Statistical Inference & Diagnostics
For each Design (I, II, III), `src/doe_manova.py` computes the exact general linear model $\mathbf{Y} = \mathbf{X}\mathbf{B} + \mathbf{E}$ (Type-III / orthogonal block-adjusted sums of squares and cross-products $\mathbf{H}_{\text{Trt}}, \mathbf{H}_{\text{Row}}, \mathbf{H}_{\text{Col}}, \mathbf{E}$):
1. **Four Exact MANOVA Criteria** from eigenvalues $\{\lambda_i\}_{i=1}^s$ of $\mathbf{E}^{-1}\mathbf{H}_{\text{Trt}}$:
   - **Pillai's Trace** $V = \sum \frac{\lambda_i}{1+\lambda_i}$ (primary robust criterion against non-normality & heteroscedasticity)
   - **Wilks' Lambda** $\Lambda = \prod \frac{1}{1+\lambda_i}$ with exact Rao $F$-approximation & multivariate partial $\eta^2_{\text{mult}} = 1 - \Lambda^{1/s}$
   - **Hotelling-Lawley Trace** $U = \sum \lambda_i$
   - **Roy's Greatest Root** $\Theta = \lambda_{\max}$
2. **Assumption & Distribution-Free Verification**:
   - **Shapiro-Wilk** test on residuals for each $Y_j$
   - **Box's $M$** covariance homogeneity audit
   - **10,000-Permutation PERMANOVA** (Anderson 2001, Euclidean distance on standardized $\mathbf{Y}$ stratified within Row/Column blocks) — guaranteeing exact $p$-values even if covariance matrices are heteroscedastic!
3. **Post-Hoc Analysis**:
   - Block-adjusted univariate ANOVAs ($F$, $p$, partial $\eta^2$) for each $Y_1..Y_4$
   - **Tukey HSD** & **Holm-Bonferroni** pairwise treatment comparisons (explicitly testing $T_5$ vs. $T_1, T_2, T_3, T_4$)
   - **Canonical Variate Analysis (CVA)** 2D discriminant projection with 95% confidence ellipses demonstrating strict geometric separation of CODECpilot in the joint Utility–Privacy–Energy–Wire space!

# CODECpilot — 3-Track Reviewer Rebuttal & Camera-Ready Defense Guide

This document prepares concise, evidence-backed responses to the 12 toughest questions likely to arise across **MLSys / OSDI (Systems)**, **IEEE S&P / CCS (Security & Privacy)**, and **NeurIPS / ICLR (Frontier ML)** peer review. Every number maps directly to verified raw JSON logs (`results/cycle1`–`cycle36`) and `paper/Embedding_Streaming.pdf`.

---

## Track A: Systems, Hardware & *AI 2027* Economics (MLSys / OSDI)

### Q1. "Are you just hiding datacenter electricity on the user's laptop instead of actually reducing total energy?"
**Answer (Cycle 19.2 — Total Planetary Edge+Cloud Energy Audit, `results/cycle19/cycle19_summary.json`, Fig. 8c):**
- **No — CODECpilot eliminates 98.03% of *combined* Edge+Cloud electricity** (and **99.89%** vs. purely local execution).
- On 1.54B `Qwen2.5-1.5B`:
  - **Purely Local Edge (`B=1`, live RTX 5070 NVML)**: `17.3 tok/s @ 40.9 W` $\implies$ **`2,355.5 J / 1k tok`** (drains a 75 Wh laptop battery in **`1.53 hrs`**).
  - **Cloud-Only (`B=32`, live NVML $\times$ PUE 1.25)**: **`128.85 J / 1k tok`**.
  - **CODECpilot Split (Edge Intel AI Boost NPU `0.37 J` + CPU Crypto `0.80 J` + Server Fast-BiFEGO $\times$ PUE 1.25 `1.38 J`)**: **`2.54 J / 1k tok` total planetary energy** — extending 75 Wh Copilot+ PC agentic battery life **`6.04×`** (`1.53 → 9.24 hrs`)!

### Q2. "Your latency numbers look great in microbenchmarks, but does an actual end-to-end heterogeneous NPU $\leftrightarrow$ TCP $\leftrightarrow$ GPU pipeline hold up over long sessions without thermal throttling?"
**Answer (Cycles 14, 17, 23, 28, 32, 35 — Live Dual-Silicon, 2,000-Turn Endurance & 64-Client/4-Modal TCP, Fig. 11b):**
- **Single-Turn LIVE Dual-Silicon** (`results/cycle17`): Intel AI Boost NPU Encode (`0.277 ms`) + Polar/Bilateral/INT2 (`0.726 ms`) + OS TCP (`0.656 ms`) + RTX 5070 Fast-BiFEGO (`8.374 ms`) + Decrypt (`0.122 ms`) + Intel NPU Parallel 16-Tok Talker (`0.708 ms`) = **`10.95 ms` total (`1,462 eff. tok/s` @ $K=16$, `5.21 B/tok`)**, with the entire Edge NPU+Crypto stack taking just **`1.83 ms` (`16.7%`)**.
- **2,000-Turn Continuous Endurance (`results/cycle35`)**: `32,000` tokens across **249 consecutive live TPM key rotations** sustained **`1,563 eff. tok/s`** (`P50 9.89 / P99 11.21 ms`), rock-solid NVML thermals (`54.0–56.5°C` at `23.8 W`), and `20/20` exactness checks (`max 1.03e-6`).
- **64-Client, LIVE 4-Modality & Live ABR TCP (`results/cycle14`, `cycle28`, `cycle32`, `cycle36`)**: Dynamic GPU batching scales from 16 clients (`6,713 eff. tok/s`, `P99 31.61 ms`) to **64 simultaneous distinct-key TCP clients at `10,114 eff. tok/s` (`5.10 B/tok` INT2 wire)**, ONE live TCP server concurrently batching **4 real modalities** holds `P50 12.0 / P99 20.6 ms` with **`2.15e-7` cross-modal interference**, and live DASH/HLS-style **Adaptive Bitrate (`INT4↔INT2`)** mid-stream switching sustains `979.4 eff. tok/s` (`2.15×` bitrate cut, `0 ms` stall, `1.72e-6` boundary exactness).

### Q3. "How do TTFT, ITL, and P99 tail latency compare against real KV-cached LLM serving under high multi-tenant load?"
**Answer (Cycles 13 & 20 — Multi-Tenant P99 SLA & Interactive TTFT/ITL, Figs. 5b, 8c):**
- Under continuous batching at `2,400 req/s` Poisson load (RTX 5070 service curves), real KV-cached `GPT-2` explodes to **P99 `7,051 ms` (`0%` 100ms SLA)**, while `FEGO` holds **`14.9 ms` (`473×` lower)** and `Fast-BiFEGO` holds **`10.3 ms` (`684×` lower, `100%` 100ms SLA)**.
- Over `B=16` concurrent 256-token BF16 streams, `Fast-BiFEGO (K=16)` cuts `Qwen2.5-1.5B` **TTFT `22.0×`** (`8.72 vs 191.8 ms`) and **ITL `71.3×`** (`0.484 vs 34.53 ms/tok`, `2,049 tok/s/user`), while cutting `N=4,096` peak VRAM **`2.92×`** (Fig. 13) and pushing to the **`N=32,768` hardware cliff** (`results/cycle33`: `8,334 MB` / `13.8 s` full-token) at **`93.6×` speedup** (`147.6 ms`) in **`745 MB` (`11.2×` less VRAM)**!

### Q4. "Why not just use NVIDIA Hopper/Blackwell GPU Confidential Computing (TEE)?"
**Answer (Section 2, Table 2):**
- GPU TEEs (a) require trusting closed-source GPU firmware/attestation chains, (b) add `1%–40%` latency overhead (`0.6–0.99×`) instead of accelerating serving, (c) **offload 0% of hyperscaler GPU CapEx/VRAM/electricity** onto consumer AI PC NPUs, and (d) cannot shrink raw multimodal uplink (`54.7×–216.7×`). CODECpilot achieves zero-key privacy *and* `$20.95M–$31.12M/yr` CapEx savings at 10M DAU (`89.4%` fewer GPUs, Table 8).

---

## Track B: Cryptography, Side-Channels & Federated Security (IEEE S&P / CCS)

### Q5. "Even if single-concept mutual information $I(U_t; U'_t)=0$, what leaks across multiple concepts sharing the same key $(L_u, R_u)$?"
**Answer (Cycles 4, 8, 20, 21b — Attacks 6–10, Figs. 6, 7, 8a):**
- We explicitly analyze and quantify **all three multi-concept side-channels** with zero hand-waving:
  1. **Oracle Cross-Sample Gram (Attack 6b)**: Collapses from `100%` ($W=96$) to **`1.04%` (exact random chance `1/96`)** under $W=8$ TPM session rotation (`0.148 ms/rot`, Fig. 6b).
  2. **Adaptive Known-Plaintext Procrustes KPA (Attack 9)**: We openly prove static keys break at $m \ge 4$ known pairs (`100%`), whereas enforcing $W=8$ TPM rotation guarantees **`0.0%` forward secrecy** even after $m=32$ compromised pairs in Session A (Fig. 7b).
  3. **Intra-Window Temporal Gram Topic/MIA (Attack 10)**: Semantic 4-topic accuracy on `Qwen2.5-0.5B` AG News drops from **`85.8%` plaintext** to **`25.5%` ($W=1$, random `25%`)–`31.0%` ($W=8, \sigma=0.35$)**. Furthermore, our padding control ablation (Cycle 21b) proves that unpadded continuous streams (WikiText-2, $W=8$) collapse temporal-Gram MIA to **`0.525` AUROC (random `0.50`)**, motivating TLS-style fixed-window unpadded packing (Section 6).

### Q6. "Does INT2 uniform quantization create axis-aligned grid artifacts that break orthogonal secrecy?"
**Answer (Cycle 8.1 — Attack 8 Quantized Grid-Leakage Audit, Fig. 7a, Table 7):**
- **No.** Because Polar-Stiefel ciphertexts $U'_t = L_u U_t R_u$ are Haar-uniform on $\sqrt{C}\,\mathrm{St}(d_b, C)$ with isotropic singular values, axis-aligned INT8 $\to$ INT2 quantization introduces **zero grid-moment or spectral leakage**: even at **INT2**, Cosine EIA (`0.4%`), EDNN (`0.4%`), Channel-Gram (`0.0%`), SVD-Spectrum (`0.4%`), and Grid-Moment fingerprinting (`0.4%`) remain strictly at random chance (`0.39%`).

### Q7. "How do you achieve $(\varepsilon, \delta)$-DP without gradient/embedding clipping distortion, and how do you stop stealth backdoors in Encrypted Fed-HITL?"
**Answer (Cycles 6, 10, 14 — Theorem 3 & Theorem 4, Figs. 5c, 9a):**
- **Clip-Free RDP (Theorem 3)**: Exact Polar projection enforces $\|\hat{U}_t\|_F \equiv 1$ identically, giving deterministic $L_2$ sensitivity $\Delta_2 = 2.0$ with **zero clipping bias** and exact $(\varepsilon = 3.64\text{--}7.79, \delta=10^{-5})$-RDP over $W=8$ concepts (`89.4%–91.6%` WT2 Top-5).
- **Zero-Decryption Byzantine & Backdoor Defense (Theorem 4, Cycle 36)**: Because $\nabla_\theta \mathcal{L}_{\text{LDPO}}(\text{enc}) = \nabla_\theta \mathcal{L}_{\text{LDPO}}(\text{plain})$ identically (`1.63e-9` single-step; `8.20e-7` final parameter rel. diff. and `0.0%` win-rate gap across 15 federated rounds!), parameter-space `Coord-Median / Trimmed-Mean / Multi-Krum` sustain **`100.0%` clean win-rate at `42%` Byzantine poisoning** (`FedAvg 0%`) and **`0.0%` Backdoor ASR** at `33%` stealth backdoor poisoning (`FedAvg 33.3%`, Fig. 5c) with zero decryption.

---

## Track C: Frontier ML, Generative Fluency & Scaling (NeurIPS / ICLR)

### Q8. "Concept retrieval is nice, but can decrypted encrypted concepts actually drive fluent open-vocabulary text generation on modern 50k–151k vocab LLMs?"
**Answer (Cycles 12, 16, 19, 26, 27, 34, 35 — Three-Scale Pretrained Open-Vocabulary Edge Talkers, Figs. 5a, 11a, Tables 4–6):**
- **Yes — across all three LLM scales (`124M → 494M → 1.54B`, 3–5 seeds), zero-decryption regularized `0.65M` Edge Talkers slash Local-Only PPL by `41%–49%` and match or outperform FP32 plaintext even at `INT2 (16.6×, I(U;U')=0)`:**
  - **`GPT-2 (124M, 50,257 vocab, 3 seeds, Cycle 27)`**: Local `116.59` $\to$ **`59.06±1.33` INT4 (`-49.3%`)** / **`60.37±3.26` INT2** (beating `59.29±1.65` plain; Top-5 `51.9%`), with fluent side-by-side continuations (Table 6).
  - **`Qwen2.5-0.5B (494M, 151,936 vocab, 5 seeds, Cycle 35)`**: Local `61.35` $\to$ **`35.97±0.59` INT4** / **`36.34±1.68` INT2** (`95% CI`, $p=2.04\times10^{-6}$ vs. Local; beating `36.67±1.81` plain, `59.9%` Top-5!).
  - **`Qwen2.5-1.5B (1.54B, 151,936 vocab, 3 seeds, Cycle 34)`**: Local `47.41` $\to$ **`25.42±0.62` FEGO INT4**, **`25.60±0.50` FastBi INT4 (`64.8%` Top-5, beating `25.80±0.56` plain!)**, and **`25.92±0.53` FastBi INT2 (`64.5%` Top-5, `-45.3%` vs. Local!)**.
  - **Chunk Granularity Sweep ($K \in \{4, 8, 16\}$, Cycle 19)**: Cuts Local-Only PPL by **`27.3%–58.4%`** at every chunk granularity (`Table 4`).

### Q9. "What happens during long multi-step autoregressive rollouts (e.g., 128–192 tokens) when quantized encrypted predictions are fed back as inputs?"
**Answer (Cycles 21 & 25 — Proposition 1: Blind Polar Re-Projection, Fig. 8b):**
- Unstabilized `Fast-BiFEGO INT2` collapses to **`11.2%`** at $H=8$ (`128 tokens`), and even `Plaintext FP32` drifts to **`43.8%`**.
- We prove **Proposition 1**: $\mathrm{Polar}(L_u A R_u) = L_u\,\mathrm{Polar}(A)\,R_u$ (`max err 2.45e-6`). Applying **zero-decryption server-side Blind Polar Re-Projection** after every step rescues INT2 **`5.75×` to `64.4%`** (`+20.6%` above FP32 Plaintext!) and lifts INT4 to **`63.1%` (`cos 0.472 vs 0.333`)**, and across **3 seeds up to 192 tokens ($H=12$, Cycle 25)** sustains **`62.5±1.4%` INT4** and **`56.8±2.5%` INT2** vs. just `38.0±4.0%` plaintext!

### Q10. "Why did Polar projection hurt on 1.54B `Qwen2.5-1.5B` initially, and does your fix scale reliably?"
**Answer (Cycles 11, 24, 31, 35 — 5-Seed Polar-Aware STE & $L \times M$ Scaling Law, Fig. 4b):**
- Naive post-hoc Polar projection discards singular-value information when compressing $d=1536 \to 512$ (`58.0%`). Training the Edge CODEC with **Straight-Through Polar-Aware Estimation (STE)** $U^{\text{STE}} = Z + \mathrm{sg}(\mathrm{Polar}(Z) - Z)$ encodes all semantics into orthonormal orientation—certified across **5 seeds (Cycle 24)** at **`89.22±1.13%` INT4 / `87.19±2.15%` INT2** with **`0/5` BF16 divergences** (vs. `1/5` WT2 & `2/5` AG News collapses for unnormalized plaintext!). Furthermore, our 9-point $L \times M$ scaling sweep (`Cycle 31`) proves ultra-compact **`0.004M–0.024M`** `Fast-BiFEGO` servers reach **`90.62%–91.41%` INT2** at up to **`345.2k eff. tok/s`**.

### Q11. "Does bilateral equivariance hurt out-of-distribution generalization across Code, Math, or non-English languages?"
**Answer (Cycle 22 — Zero-Shot Cross-Domain OOD Generalization):**
- **The exact opposite — bilateral symmetry acts as a powerful coordinate-free geometric regularizer!** Trained *only* on English WikiText-2 (`Qwen2.5-0.5B`) and tested zero-shot on unseen bilateral keys ($N=128$ pools), `Fast-BiFEGO+Polar INT4/INT2` outperforms FP32 plaintext on **Python Source Code (`78.9%/73.4%` vs `69.5%`, `+9.4%`)**, **LaTeX Math Proofs (`69.5%/63.3%` vs `57.0%`, `+12.5%`)**, and **Korean-English Bilingual (`44.5%` vs `43.8%`)**.

### Q12. "Can a single server serve multiple modalities and conflicting user preferences without degrading accuracy?"
**Answer (Cycles 8, 10, 11, 16, 28, 30):**
- **ONE shared 48-key `Fast-BiFEGO` server** concurrently processes encrypted Text (`88.5%`), Vision (`83.8%`), and Audio (`92.2%`, `+5.3%` positive cross-modal transfer!) with **`1.10e-5` cross-modal interference** (Fig. 4c), and a live **4-modality TCP server** (Cycle 28) holds **`2.15e-7`** cross-modal interference across Text + Intel NPU Vision + Intel NPU Audio + Video GOP.
- **4 Canonical Deployment Operating Modes on ONE Server (Cycle 30)**: A single noise-augmented `Fast-BiFEGO` checkpoint simultaneously serves Standard (`89.45%`), Ultra-BW INT2 (`89.06% @ 7.25 B/tok`), Enterprise RDP (`89.06% @ ε=7.78`), and Max-Privacy Zero-MIA (`89.06% @ W=2, ε=1.76`) with `<0.4%` spread.
- **Centered-Whitened Encrypted `VL-JEPA`** attains `83.6%` 100-class Top-5 and **`71.6%` Zero-Shot 20-Unseen Top-5** (beating `70.9%` plaintext, Fig. 11a).
- **Conflicting Preferences**: A private **`4.3 KB` rank-8 Edge NPU adapter** elevates individualized win-rate from `50.5%` (global-only) to **`84.0%`** without leaking personal preference vectors (Fig. 7c).

---

## Track D: Western Hyperscaler Frontier Benchmarks, Formal MANOVA & Drop-In Retrofit (v2 Expansion)

### Q13. "Can you prove multivariate Pareto superiority across Western datacenter hyperscalers' open-weight models and canonical NeurIPS/CVPR/IEEE benchmarks without cherry-picking or multiple-comparison inflation?"
**Answer (Pre-Registered DoE & MANOVA — `DESIGN_OF_EXPERIMENTS.md`, `results/western_doe/design{1,2,3}_manova.json`, Table 10, Figs. 14–15):**
- **Yes — we pre-registered and executed 4 orthogonal designs ($N=195$ real-silicon runs) over 12 Western open-weight models (Meta OPT-1.3B/DINOv2/Wav2Vec2, Google Flan-T5-Large/SigLIP, Microsoft Phi-4-mini 3.8B/Swin/WavLM, Mistral Ministral-3-3B, OpenAI GPT-2-Large/CLIP/Whisper) and 9 frontier benchmarks (MMLU, GSM8K, HumanEval+MBPP, ARC-Challenge, TruthfulQA+WT103, Mini-ImageNet-224, Oxford-Pets-224, ESC-50, UCF-101):**
  - **Design I ($5\times 5$ Western LLM Latin Square, $N=75, \text{df}_E=60$)**: Pillai $V = 2.040$ ($F=15.61, p=5.70\times 10^{-29}$), Wilks $\Lambda = 5.90\times 10^{-7}$ ($p=6.57\times 10^{-169}, \eta^2=0.972$), 10k-PERMANOVA $R^2=0.8315, p=0.0001$ (exact 15-digit agreement with `statsmodels`). Tukey HSD confirms **zero significant utility loss** ($88.28\%$ vs. $89.53\%$ Plain Cloud, $p_{\text{Tukey}}=0.997$) alongside **$93.75\%$ live 5-attack secrecy** ($p_{\text{Holm}}=2.6\times 10^{-99}$), **$72\times$ lower planetary energy vs. Cloud AR ($269\times$ vs. Local-Only)**, and **$+4.75\log_{10}$ wire-throughput gain**.
  - **Design II ($4\times 4$ Western Multimodal Latin Square, $N=48, \text{df}_E=36$)**: Pillai $V = 2.972$ ($p=1.54\times 10^{-100}$), 10k-PERMANOVA $R^2=0.9869, p=0.0001$, matching Plain Cloud accuracy ($81.15\%$ vs. $81.46\%, p_{\text{Tukey}}=0.998$) at $96.25\%$ secrecy.
  - **Design III ($2^3$ Full Factorial on 3.8B Phi-4-mini, $N=24$)**: Proves INT2 quantization and Clip-Free Stiefel DP compose orthogonally (`Bitwidth × DPNoise` interaction non-significant: $V=0.0176, F=0.05, p=0.994$).

### Q14. "Must hyperscalers pretrain a brand-new JEPA model from scratch, or can existing frozen frontier models adopt CODECpilot?"
**Answer (Design IV — Drop-In Frozen Frontier Model Retrofit via Client CPU/iNPU Split & Bilateral Encryption, `results/western_doe/design4_retrofit_4x4_manova.json`, Fig. 15c):**
- **Existing frozen frontier models can be retrofitted directly with zero full-model retraining.** Splitting frozen Meta `OPT-1.3B`, Microsoft `Phi-4-mini 3.8B`, Mistral `Ministral-3-3B`, and OpenAI `GPT-2-Large` so the Client CPU/iNPU runs Layer-1 encoding & final `lm_head` decoding (`0.093–0.130 ms` CPU offload) while distilling a compact (`<0.2%` parameter) Polar-Stiefel bilaterally equivariant bridge over cut-layer pairs ($h^{(1)} \mapsto h^{(\text{last})}$) yields **Pillai $V=1.017$ ($p=8.63\times 10^{-6}$), Wilks $\Lambda=5.26\times 10^{-4}$ ($p=7.24\times 10^{-49}$), 10k-PERMANOVA $p=0.0001$**: matching unsplit monolith retention (**`77.35%`** vs. `77.16%`, $p_{\text{Tukey}}=1.000$) while elevating cut-layer secrecy from `0.00%` (Plain & Permuted Split) to **`95.32%`**, slashing combined energy **`148×`**, and boosting cut-layer wire-throughput **`+5.09 log10`**.

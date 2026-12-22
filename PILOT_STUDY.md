# Embedding Streaming & CODECpilot: Pilot Study and Literature Survey

> **Final Manuscript Title**: *Embedding Streaming: Encrypted Federated Inference via Client–Server Codec Architectures* ([`paper/Embedding_Streaming.pdf`](paper/Embedding_Streaming.pdf))  
> **Author**: ShimSoonYong  
> **Reference Dashboard**: [AI 2027 Outlook Dashboard (hollobit.github.io/AI2027)](https://hollobit.github.io/AI2027/)

---

## 1. Executive Summary: Thesis Validation & Pilot Conclusions

This pilot study investigates the core thesis that **just as internet video streaming scaled globally by separating compressed bitstreams from consumer-side decoders—shifting reconstruction workloads to client silicon—foundation model serving should transition to *embedding streaming* via client-side encrypted neural codecs (`CODECpilot`) and zero-decryption equivariant server inference (`FEGO-JEPA` / `Fast-BiFEGO-JEPA`)**.

### Four Key Validated Findings
1. **Macro-Economic Necessity (AI 2027 Empirical Grounding)**: Hyperscaler AI CapEx is projected to reach **$1.03T–$1.68T in 2027**, pushing Big-5 combined free cash flow (FCF) to roughly **-$200B**. With an **88% probability of continued DRAM/HBM supply shortages**, memory accounts for **over 50% of hyperscaler AI CapEx**, while rising DRAM costs are projected to contract 2027 smartphone shipments by **-6%**. Purely local serving of monolithic frontier models on 128–512 GB workstation RAM cannot scale to the consumer mass market under these memory constraints; partitioning workloads onto mainstream **8–64 GB AI PCs** via encrypted embedding streaming is a structurally viable alternative.
2. **Hardware–Workload Alignment (Client NPU Asymmetry)**: Empirical NPU characterization studies (*Is Your NPU Ready for LLMs?*, *ShadowNPU*, *llm.npu*, *HeteroLLM*) show that sequential autoregressive decoding is memory-bandwidth bound on LPDDR5x and yields only `1.05×–1.2×` speedup on laptop NPUs, whereas compute-bound multimodal encoding and single-pass parallel decoding align directly with NPU matrix arrays. CODECpilot maps compute-dense encoders and parallel decoders to NPU while placing dispatch-sensitive lightweight lookup and cryptography on CPU/iGPU cores.
3. **Identified Research Gap**:
   - **MPEG FCM (ISO/IEC 23088-2)** standardizes feature coding for vision analytics (`>85%` bitrate reduction) but lacks generative bidirectional decoding, multimodal MoE codecs, and end-to-end encryption.
   - **VL-JEPA / LLM-JEPA / JEPA-Reasoner / LCM (SONAR)** demonstrate continuous latent prediction and selective decoding (`2.85×` fewer decode ops) without edge–cloud encrypted streaming.
   - **ConjFormer** demonstrates orthogonally equivariant encrypted inference without decryption (`~0.4%` PPL overhead) but does not extend to bilateral Polar-Stiefel secrecy ($I(U_t; L_u U_t R_u) = 0$), compressed multimodal codecs, or Byzantine-resilient federated preference alignment.
   - **Contribution**: Combining a client-side MoE Universal Embedding Codec + hardware-TPM Polar-Stiefel bilateral encryption + zero-decryption Fast-BiFEGO server inference + key-invariant federated alignment fills an explicit architectural gap across ML systems and privacy-preserving inference.
4. **Addressing Critical Security & Bandwidth Objections**: Naive permutation obfuscation is broken by inversion attacks (*Hidden No More*, EDNN), and naive per-token high-dimensional embedding transmission increases bandwidth. Section 5 details our mathematical and systems solutions (concept-level $K=16$ compression + exact Stiefel manifold whitening + $W=8$ TPM key rotation).

---

## 2. Macro-Infrastructure Evidence from the AI 2027 Outlook

Key quantitative forecasts extracted from [`https://hollobit.github.io/AI2027/`](https://hollobit.github.io/AI2027/) ground the economic motivation in Section 6 of [`paper/Embedding_Streaming.pdf`](paper/Embedding_Streaming.pdf):

### 2.1 Server CapEx, Memory & Power Bottlenecks

| Dimension | AI 2027 Empirical Forecast | Source | Implication for Embedding Streaming |
| :--- | :--- | :--- | :--- |
| **Hyperscaler CapEx** | Big-4 2026 ~$725–$750B; 2027 consensus **Big-4 $1.03T** (S&P), **Big-5 $1.27T** (JPM), **Global $1.68T** (Citi) | Part 11, Part 22 | Centralized serving CapEx approaching balance-sheet limits |
| **FCF & Financing** | 2027 Big-5 combined FCF **~-$200B deficit** (Bloomberg); $450B AI investment-grade debt; $2.8T off-balance-sheet commitments (Moody's) | Part 2, Part 11 | Strong structural pressure to reduce recurring server GPU CapEx |
| **Revenue Gap** | Only **3–4%** of S&P 500 companies quantify direct AI profit contribution | Part 2, Part 22 | Pure server scaling faces B2C monetization tension |
| **DRAM / HBM Scarcity** | Memory shortage probability **88%**; memory **>50% of hyperscaler CapEx** (Deloitte); HBM4 price $2.05 → **$3.00–$5.50/Gb**; smartphone shipments **-6%** | Part 2, Part 11 | Mass-market 128–512 GB local-only AI is economically infeasible |
| **Power & Siting** | Global AI compute **45 GW (2026) → 82 GW (2027) → 300 GW (2030)** (Bruegel); ~40% of 2026 datacenter builds delayed >3 months | Part 11, Part 27 | Physical datacenter power/siting bottlenecks motivate client offload |

### 2.2 Token Economics (Jevons Expansion) & Hybrid Edge–Cloud Adoption

| Dimension | AI 2027 Empirical Forecast | Source | Implication for Embedding Streaming |
| :--- | :--- | :--- | :--- |
| **Jevons Expansion** | Per-token unit prices drop while agentic token volume grows **3–6×/yr**; B200 hourly rental doubled from **$4.40/hr → $8.08/hr** | Part 17, Part 2 | Model compression alone does not curb total server spend |
| **Hybrid Serving** | Enterprise hybrid edge–cloud workloads forecast to grow from **<10% (2026) → >80% (2030)** (Gartner) | Part 2, Part 18 | Aligns directly with client–server split inference |
| **Edge NPU Underutilization** | Edge GenAI adoption **1–5%**; memory bandwidth limits sequential decoding on consumer NPUs | Part 6b, Part 18 | Motivates compute-bound encoding & parallel decoding on NPU |
| **Sparse On-Device MoE** | Active-4B sparse MoE models with 2-bit QAT maturing for consumer silicon | Part 18 | Validates sparse MoE client-side codec architecture |
| **Embedding Privacy & Crypto-Agility** | Cloud embeddings increasingly governed as sensitive personal data; modular cryptographic rotation recommended | Part 16, Part 18, Part 23 | Motivates hardware-TPM bilateral encryption with $W \le 8$ key rotation |

---

## 3. Systematic Literature Matrix (Six Research Tracks)

Complete BibTeX entries for all cited works are maintained in [`references.bib`](references.bib).

- **Track A — Feature Coding & Embedding/State Streaming**: MPEG FCM / ISO/IEC 23088-2 (`arXiv:2512.10209`), CacheGen (`ACM SIGCOMM 2024`), SplitCom (`arXiv:2602.10564`), Adaptive Split Computing (`arXiv:2511.04002`), End-Edge-Cloud Split Computing Survey (`arXiv:2612.10434`).
- **Track B — Collaborative Edge–Cloud & Speculative Decoding**: SLED (`ACM SEC`), DSSD (`ICML`), PipeSD, Privacy-Aware Split Speculative Decoding over WANs (`arXiv:2602.16760`), Splitwise (`ACM UCC 2025`).
- **Track C — Latent World Models & Continuous Concept Modeling**: VL-JEPA (`arXiv:2512.10942`), JEPA-Reasoner (`arXiv:2512.19171`), LLM-JEPA (`arXiv:2509.14252`), DLLM-JEPA (`arXiv:2606.00091`), Large Concept Models / SONAR (`arXiv:2412.08821`), Coconut (`ICLR`), V-JEPA 2 (`arXiv:2506.09985`).
- **Track D — Encrypted Inference & Inversion Attacks**: Hidden No More (`arXiv:2505.18332`), EDNN Embedding Inversion (`EMNLP`), ConjFormer (`arXiv:2606.16461`), EncryptedLLM / CKKS FHE baselines (`ICML`).
- **Track E — Multimodal MoE Codecs & Edge NPU Systems**: MoEMB (`arXiv:2609.08663`), Unified-GRPO (`arXiv:2509.09666`), AutoNeural (`arXiv:2512.02924`), *Is Your NPU Ready for LLMs?* (`ACM POMACS 2026`), ShadowNPU (`ACM MobiSys 2025`), `llm.npu` (`ASPLOS 2025`), `HeteroLLM` (`SOSP 2025`).
- **Track F — Privacy-Preserving Federated RLHF & Byzantine Robustness**: FedRLHF (`AAMAS`), FedBis (`arXiv:2407.03038`), Split Federated Fine-Tuning (`arXiv:2609.09794`), Coord-Median / Trimmed-Mean / Multi-Krum.

---

## 4. Architectural Mapping: Video Streaming vs. Embedding Streaming

| Dimension | Video Streaming (H.264 / HEVC / AV1) | Monolithic AI Serving (Cloud / Local) | **Embedding Streaming (CODECpilot)** |
| :--- | :--- | :--- | :--- |
| **Compute Partition** | Server encodes once / **Edge hardware decoder** | Cloud monopoly (CapEx wall) or Local monopoly (128–512 GB RAM) | **Client RAM+NPU: MoE Codec + Vocab/KV + Parallel Talker** / **Server GPU: Equivariant JEPA Trunk** |
| **Wire Payload** | Compressed bitstream (DCT / motion vectors) | Raw pixels, audio, tokens, or full KV caches | **Compressed & bilaterally encrypted concept stream** (`5.1–5.6 B/tok` at INT2) |
| **Hardware Fit** | Dedicated consumer VPU/decoder silicon | Consumer NPU underutilized on memory-bound AR | **Compute-bound encoding & parallel decoding on NPU; lightweight lookup on CPU/iGPU** |
| **Privacy** | Transport TLS (server sees plaintext) | Plaintext server exposure (inversion attacks) | **TPM-keyed Polar-Stiefel encryption ($I(U_t; U'_t)=0$) + zero-decryption equivariant server** |
| **Personalization** | One-way distribution | Centralized logging & retraining | **Encrypted Latent DPO (Byzantine/backdoor resilient) + private 4.3 KB client adapter** |

```mermaid
flowchart LR
    subgraph Edge["Client AI PC (8-64 GB RAM + NPU + CPU/iGPU + TPM 2.0)"]
        direction TB
        IN["Multimodal Input<br/>(Text / Vision / Audio / Video)"] --> ENC["Memory-Scaled Client Codec<br/>(Vocab + Tiered KV + Sparse MoE)"]
        ENC --> POLAR["Exact Polar-Stiefel Projection<br/>U_t in sqrt(C)*St(d_b, C)"]
        KEY["Hardware TPM 2.0 Root Secret<br/>HKDF-SHA256 -> Mezzadri QR (W=8)"] --> EENC["Bilateral Encryption<br/>U'_t = L_u U_t R_u + eta_t"]
        POLAR --> EENC
        EDEC["Client Decryption<br/>U_hat = L_u^T Y' R_u^T"] --> DEC["Parallel Talker / lm_head<br/>+ ClientDetailRefiner + 4.3 KB Adapter"]
        KEY --> EDEC
        DEC --> OUT["Rendered Output"]
        OUT --> FB["Local Preference Feedback<br/>(Encrypted Latent DPO)"]
    end

    subgraph Cloud["Untrusted Server GPU Cluster (Zero Keys)"]
        direction TB
        PRED["Fast-BiFEGO-JEPA Server Trunk<br/>f_theta(L U R) = L f_theta(U) R<br/>+ Blind Polar Re-Projection"]
        RL["Byzantine-Resilient Aggregator<br/>(Coord-Median / Multi-Krum)"]
        FB -. "Encrypted LDPO Updates" .-> RL
        RL --> PRED
    end

    EENC == "INT4 / INT2 Encrypted Concept Stream" ==> PRED
    PRED == "Encrypted Predicted Concepts" ==> EDEC
```

---

## 5. Resolving Critical Reviewer Objections

1. **Bandwidth Paradox on Text**: Transmitting per-token 4096-dim FP16 vectors expands bandwidth. CODECpilot aggregates $K=16$ tokens into a single concept matrix (`512` floats) and applies Polar-Stiefel preconditioned INT4/INT2 + zlib coding (`5.1–5.6 B/tok`), reducing server attention complexity by $O((N/K)^2)$ while compressing vision/audio/video streams by `39.5×–216.7×`.
2. **Multi-User Shared Server Without Decryption**: Distinct clients hold distinct hardware-derived bilateral keys $(L_u, R_u) \in \mathrm{O}(C) \times \mathrm{O}(d_b)$. Because Fast-BiFEGO-JEPA is strictly bilaterally equivariant ($f_\theta(L_u U_t R_u) = L_u f_\theta(U_t) R_u$), a single shared server batches heterogeneous users concurrently with zero key disclosure and $<10^{-6}$ equivariance error.
3. **Inversion, Spectral, Grid & KPA Cryptanalysis**: Exact Polar-Stiefel projection removes singular-value spectra ($\mathrm{SV\text{-}CV} = 0.0000$, $I(U_t; U'_t) = 0$), neutralizing Attacks 1–8 to random chance (`0.0%–0.4%`), while $W=8$ TPM key rotation (`0.148 ms`) yields `0.0%` forward recovery under Attack 9 (Procrustes KPA) and unpadded packing reduces Attack 10 MIA AUROC to `0.525`.
4. **Diminishing Returns & Hardware Calibration Boundaries**: Pre-registered Design V ($N=216$, 8–64 GB) explicitly tests both monotonic scaling (Jonckheere–Terpstra $Z=+10.65$) and diminishing marginal returns above 32 GB (orthogonal quadratic contrast $t=-3.00, p=0.0031$), while Section 6.3 and Appendix C separate directly measured silicon telemetry from model-calibrated B200 datacenter projections.

---

## 6. Summary of Experimental Validation (Pilot Cycles 1–36 & Pre-Registered Designs I–V)

The initial pilot prototypes (Cycles 1–36) validated core theorems, 10-attack cryptanalysis, real Intel Core Ultra 9 386H + Intel AI Boost NPU + RTX 5070 dual-silicon execution (`10.95 ms` end-to-end, `1,563 eff. tok/s` over 2,000 turns), `32k` long-context VRAM scaling (`11.2×` VRAM relief, `93.6×` speedup, `684×` P99 SLA reduction), and Byzantine/backdoor-resilient Encrypted LDPO (`100%` win-rate at `42%` Byzantine clients, `0.0%` ASR at `33%` backdoors).

These findings were subsequently expanded into **five pre-registered MANOVA campaigns ($N=598$ real-silicon runs)** reported in the final manuscript [`paper/Embedding_Streaming.pdf`](paper/Embedding_Streaming.pdf):
- **Design I ($N=168$)**: 7 Serving Paradigms × 7 Open-Weight LLMs (`0.77B–7.25B`) × 8 Benchmarks — Pillai $V = 2.6639$ ($p = 4.20 \times 10^{-122}$), `94.66%` zero-key secrecy, `9.1×–14.1×` server VRAM reduction.
- **Design II ($N=54$)**: Client RAM Offload Scaling & Controlled 3-Seed Split-Native Pre-Training — Pillai $V = 1.9957$ ($p = 5.57 \times 10^{-98}$), up to `23.21×` VRAM relief at `32k`, `24×` pre-polar distortion reduction.
- **Design III ($N=112$)**: 7 Serving Paradigms × 7 Multimodal Foundation Encoders × 4 CVPR/IEEE Benchmarks (incl. UCF-101) — Pillai $V = 2.9798$ ($p = 8.35 \times 10^{-102}$), `82.50%` accuracy, `96.64%` secrecy.
- **Design IV ($N=48$)**: Post-Hoc Frozen Frontier Retrofit — Pillai $V = 1.0170$ ($p = 8.63 \times 10^{-6}$), utility parity (`77.35%` vs. `77.16%`, $p_{\text{Tukey}} = 1.000$), `95.32%` secrecy, `148×` lower server energy.
- **Design V ($N=216$)**: Six-Tier System-Memory Scaling (`8–64 GB` physical RAM, `0.35B–17.55B` real client params) — Pillai $V = 2.2205$ ($p = 1.81 \times 10^{-107}$), MMLU-400 `24.5% → 69.5%`, ARC-C-400 `27.0% → 87.3%`, WT103 PPL `47.91 → 9.07`, VRAM relief `2.58× → 21.38×`, flat `21.3 ms` P95 TTFT at `128k` on 64 GB (`43.3×` vs. 8 GB).

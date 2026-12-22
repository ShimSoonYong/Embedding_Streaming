# Embedding Streaming: Encrypted Federated Inference via Client–Server Codec Architectures

<p align="center">
  <a href="paper/Embedding_Streaming.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20(32%20pp.)-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E7D32?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Built%20with-Antigravity%20CLI-4285F4?style=flat-square&logo=google&logoColor=white" alt="Built with Antigravity CLI">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=flat-square&logo=uv&logoColor=white" alt="uv">
  <br>
  <img src="https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA%2012.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.11 + CUDA 12.8">
  <img src="https://img.shields.io/badge/OpenVINO-2026.5%20(Intel%20NPU)-0071C5?style=flat-square&logo=intel&logoColor=white" alt="OpenVINO Intel NPU">
  <img src="https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Transformers">
  <img src="https://img.shields.io/badge/MANOVA-statsmodels%20%2B%20SciPy-150458?style=flat-square&logo=scipy&logoColor=white" alt="statsmodels + SciPy">
  <img src="https://img.shields.io/badge/Container-Docker%20%7C%20Podman-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker / Podman">
</p>

Official reference implementation (**CODECpilot**) and manuscript ([`paper/Embedding_Streaming.pdf`](paper/Embedding_Streaming.pdf)) by **ShimSoonYong** for ***Embedding Streaming: Encrypted Federated Inference via Client–Server Codec Architectures***.

Instead of co-locating vocabulary tables, long-context KV caches, and autoregressive decoding heads inside constrained datacenter GPU HBM, **embedding streaming** places memory-intensive encoding, vocabulary memory, tiered concept KV buffers (`8k–128k`), and parallel decoding on consumer AI PCs (`8–64 GB` RAM + NPU/CPU/iGPU) while streaming hardware-TPM-keyed, Polar-Stiefel bilaterally encrypted concept embeddings ($I(U_t; L_u U_t R_u) = 0$) to zero-decryption equivariant server GPUs (`FEGO-JEPA` / `Fast-BiFEGO-JEPA`).

---

## 1. Quick Start (5 Minutes)

This repository uses [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml`) inside an isolated Python 3.12 `.venv` (zero root Python pollution), with optional extras (`[llm]`, `[edge]`, `[vision]`, `[all]`) so lightweight CPU GitHub Actions CI and full CUDA 12.8 / Intel NPU setups both install cleanly.

```powershell
# 1. Clone and install dependencies
git clone https://github.com/ShimSoonYong/Embedding_Streaming.git
cd Embedding_Streaming

# Lightweight core install (works on Linux / Windows / macOS CPU CI)
uv sync --python 3.12

# Full local GPU (CUDA 12.8) + Hugging Face LLM + OpenVINO Intel NPU install
uv sync --python 3.12 --extra all --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# 2. Run the 75-line encrypted embedding streaming quickstart tutorial
uv run python examples/quickstart_embedding_streaming.py

# 3. Run built-in CLI tools
uv run codecpilot-demo      # Self-contained encrypted streaming demo (exact equivariance + TPM rotation)
uv run codecpilot-tiers     # Inspect 6 system-memory-scaled client tiers (8 GB -> 64 GB RAM)
uv run codecpilot-verify    # Verify Theorems 1-4, Prop. 1, live GPU/NPU silicon & JSON artifacts
uv run codecpilot-manova    # Print pre-registered MANOVA summary tables

# 4. Run full regression tests & manuscript numerical audit (N = 598 pre-registered runs)
uv run python -m unittest discover -s tests -v
uv run python scripts/audit_manuscript.py
```

### Minimal Python API Example (Fork-Friendly)

```python
import torch
from codecpilot import EmbeddingStreamingPipeline

# Automatically configure client codec & server trunk depth for a 32 GB AI PC
pipe = EmbeddingStreamingPipeline.for_host_ram(ram_gb=32, d_in=512)
features = torch.randn(1, 8, 512, device=pipe.device)

# Client encodes -> Polar-Stiefel projects -> TPM bilateral encrypts -> INT4 quantizes
# Untrusted server executes Fast-BiFEGO with ZERO keys -> Client decrypts & decodes
decoded, metrics = pipe.run_roundtrip(features, concept_index=0, wire_bits=4)
print(metrics)
```

---

## 2. Six-Tier Client System-Memory Scaling (Design V, $N=216$)

All six tiers were verified 100% resident in 64 GB physical RAM (`0–309 MB` swap under hierarchical $K=16$ concept KV) across 400-question MMLU, 400-question ARC-Challenge, WikiText-103, GSM8K, HumanEval+MBPP, and 40-class multimodal classification (Pillai $V = 2.2205$, $p = 1.81 \times 10^{-107}$; Jonckheere–Terpstra $Z = +10.65$; quadratic diminishing-returns contrast $t = -3.00, p = 0.0031$):

| Tier | Host RAM | Active Client Params | Live RSS (Swap) | Local KV | MMLU-400 | ARC-C-400 | WT103 PPL | VRAM Relief (Nat. / 8k) | Zero-Key Secrecy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_8G` | 8 GB | 0.35B (`Llama-3.2` INT4) | 4.63 GB (18 MB) | 8k | 24.5% | 27.0% | 47.91 | 2.58x / 2.58x | 94.92% |
| `M2_16G` | 16 GB | 1.24B (`Llama-3.2` BF16) | 9.14 GB (0 MB) | 16k | 46.8% | 51.8% | 20.60 | 4.63x / 3.33x | 95.05% |
| `M3_24G` | 24 GB | 3.84B (`Phi-4-mini` BF16) | 16.58 GB (0 MB) | 32k | 61.5% | 80.8% | 26.85 | 8.79x / 4.67x | 94.45% |
| `M4_32G` | 32 GB | 7.25B (`Mistral-7B` INT8+Ref) | 21.35 GB (0 MB) | 64k | 63.3% | 79.0% | 9.05 | 14.55x / 6.67x | 94.58% |
| `M5_48G` | 48 GB | 11.10B (2-Expert BF16) | 31.26 GB (0 MB) | 96k | 68.5% | 86.5% | 9.07 | 19.07x / 10.15x | 95.62% |
| `M6_64G` | 64 GB | 17.55B (4-Expert BF16) | 44.87 GB (309 MB) | 128k | 69.5% | 87.3% | 9.07 | 21.38x / 13.73x | 95.14% |

---

## 3. Modular Repository Architecture

```text
Embedding_Streaming/
├── src/codecpilot/                  # Clean PEP-517 Python package (`import codecpilot`)
│   ├── __init__.py                  # Top-level public API (v4.1.0)
│   ├── crypto.py & orthogonal.py    # Polar-Stiefel, bilateral codecs, SessionKeyManager (W=8)
│   ├── fego.py & bifego.py          # Zero-decryption O(d_b) & O(C)xO(d_b) server trunks
│   ├── moe.py & video.py            # Sparse MoE multimodal codec & video residual GOP codec
│   ├── vision.py                    # 128x128 Patch Polar Vision Codec + ClientDetailRefiner
│   ├── memory_tiers.py              # 6-tier RAM registry (8-64 GB), PolarSTEBridge & accounting
│   ├── federated.py & attacks.py    # Encrypted LDPO Byzantine defense & cryptanalysis suite
│   ├── models.py & pipeline.py      # Model namespace & EmbeddingStreamingPipeline orchestrator
│   ├── manova.py & stats.py         # Type-III MANOVA, 10k-PERMANOVA, JT & polynomial contrasts
│   └── verify.py & cli.py           # Theorem verifier & CLI (`codecpilot-{demo,verify,manova,tiers}`)
├── scripts/                         # Concise, reproducible benchmark, plotting & audit scripts
│   ├── download_assets.py           # Open-weight model & 12-benchmark downloader
│   ├── eval_utils.py                # Shared NVML power sampler, secrecy & dataset loaders
│   ├── run_design{1..5}_*.py        # Pre-registered Designs I-V runners (N=598 total)
│   ├── run_qualitative_{text,vision}.py  # Appendix B held-out vision & 40-cell text evaluators
│   ├── plot_*.py                    # Archival vector figure generators (Figs. 1-20)
│   └── audit_manuscript.py          # Citation, figure, tone & N=598 JSON audit
├── examples/
│   └── quickstart_embedding_streaming.py   # Runnable 75-line encrypted streaming tutorial
├── tests/
│   ├── test_codecpilot.py           # Core theorem, equivariance, MANOVA (<1e-14) & container tests
│   ├── test_memory_tiers.py         # 6-tier budget, RAM routing & Polar-STE tests
│   └── test_modular_api.py          # SessionKeyManager, ClientDetailRefiner, Pipeline & stats tests
├── paper/
│   ├── Embedding_Streaming.tex      # arXiv-ready LaTeX manuscript (Appendices A-D)
│   ├── Embedding_Streaming.pdf      # Compiled 32-page PDF (0 warnings, 0 overfull boxes)
│   └── figures/                     # 20 archival vector PDF figures
├── results/                         # Auditable JSON logs across Designs I-V (N=598) & cycles
├── PILOT_STUDY.md                   # Literature survey & pilot study report (English)
├── DESIGN_OF_EXPERIMENTS_V3.md      # Pre-registered Designs I-IV protocol
├── DESIGN_OF_EXPERIMENTS_V4_MEMORY_TIERS.md  # Pre-registered Design V protocol
├── .github/workflows/ci.yml         # Automated GitHub Actions CI verification pipeline
├── Containerfile & docker-compose.yml        # CUDA 12.8 + uv virtualization setup
└── legacy/                          # Archived legacy scripts (GUI prototype, old downloaders)
```

---

## 4. Virtualization & Containerization (Docker Desktop / Podman / WSL2)

```bash
# Build & run theorem and hardware verifier inside container (WSL2 / Docker Desktop)
docker compose up --build

# Or with Podman
podman build -f Containerfile -t embedding-streaming:v4.1 .
podman run --rm --device nvidia.com/gpu=all embedding-streaming:v4.1

# Print pre-registered MANOVA summary inside container
docker compose --profile manova run --rm codecpilot-manova
```

> [!WARNING]
> **Virtualization & Intel AI Boost NPU → CPU Fallback Notice**  
> **When executing the edge CODEC (local NPU components) inside a Linux container under WSL2 or Docker Desktop, the Windows Intel AI Boost NPU driver (WDDM / Level-Zero NPU) is not passed through to Linux container guests. Consequently, NPU calls are disabled inside the container and OpenVINO automatically falls back to multi-core CPU execution (`CODECPILOT_OV_DEVICE=CPU`).**  
> - **Server GPU workloads** execute natively on RTX / H100 / B200 CUDA GPUs inside containers via NVIDIA Container Toolkit (`--gpus all`).  
> - **To reproduce native Intel AI Boost NPU acceleration** (Vision `3.08×`, Parallel Talker `65.5×`), run the edge client natively on the Windows host with `uv run` and deploy only the server GPU inside the container.

---

## 5. Citation

```bibtex
@misc{shim2026embeddingstreaming,
  author       = {ShimSoonYong},
  title        = {Embedding Streaming: Encrypted Federated Inference via Client--Server Codec Architectures},
  year         = {2026},
  howpublished = {\url{https://github.com/ShimSoonYong/Embedding_Streaming}}
}
```

## License

Released under the [MIT License](LICENSE).

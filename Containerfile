# syntax=docker/dockerfile:1.7
# Embedding Streaming (CODECpilot) Containerfile
# Compatible with Docker Desktop, Podman, and WSL2 + NVIDIA Container Toolkit.
#
# IMPORTANT VIRTUALIZATION NOTE (Intel AI Boost NPU -> CPU Fallback):
#   Linux containers running under Docker Desktop or WSL2 cannot directly access
#   the Windows Intel AI Boost NPU (WDDM/Level-Zero NPU driver passthrough is not
#   exposed to Linux guests). Therefore:
#     - Server GPU workloads run natively on NVIDIA CUDA GPUs (`--gpus all`).
#     - Edge CODEC workloads inside this container automatically fall back from
#       OpenVINO `NPU` to multi-core `CPU` (`CODECPILOT_OV_DEVICE=CPU`).
#   For native Intel AI Boost NPU acceleration, run the Edge client natively on
#   Windows (`uv run codecpilot-verify`) and connect to the containerized GPU server.

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    CODECPILOT_IN_CONTAINER=1 \
    CODECPILOT_OV_DEVICE=CPU

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv (official static binary)
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /usr/local/bin/

WORKDIR /app

# Install Python 3.12 and dependencies first for optimal layer caching
COPY pyproject.toml README.md LICENSE ./
RUN uv python install 3.12 && \
    uv sync --python 3.12 --extra all --no-install-project --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# Copy source code, scripts, examples, tests, and verified results
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY examples/ ./examples/
COPY tests/ ./tests/
COPY results/ ./results/
COPY DESIGN_OF_EXPERIMENTS_V3.md DESIGN_OF_EXPERIMENTS_V4_MEMORY_TIERS.md ./

RUN uv sync --python 3.12 --extra all --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

EXPOSE 9090

# Default command runs the Theorem 1-4, Proposition 1 & MANOVA reproducibility suite
CMD ["uv", "run", "codecpilot-verify"]

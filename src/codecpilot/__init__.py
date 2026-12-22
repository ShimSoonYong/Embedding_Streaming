"""CODECpilot: Reference implementation of the Embedding Streaming paradigm.

Submodules:
  - ``codecpilot.crypto``       : Polar-Stiefel projection, bilateral orthogonal codecs,
                                  per-concept wire quantization, and ``SessionKeyManager``.
  - ``codecpilot.models``       : Equivariant server trunks (FEGO, BiFEGO, Fast-BiFEGO)
                                  and client-side multimodal/tiered codecs.
  - ``codecpilot.vision``       : 128x128 Polar-Stiefel Vision Codec and post-decoding
                                  ``ClientDetailRefiner``.
  - ``codecpilot.memory_tiers`` : Six system-memory-scaled client tiers (8--64 GB RAM).
  - ``codecpilot.pipeline``     : High-level ``EmbeddingStreamingPipeline`` orchestrator.
  - ``codecpilot.stats``        : Type-III MANOVA, 10k-PERMANOVA, Jonckheere--Terpstra,
                                  and orthogonal polynomial contrasts.
"""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "4.1.0"

from codecpilot.crypto import (
    BilateralCryptoCodec,
    OrthogonalLatentCryptoCodec,
    SessionKeyManager,
    quantize_per_concept,
    sample_haar_orthogonal,
    sample_per_patch_keys,
    stiefel_soft_whiten,
)
from codecpilot.memory_tiers import (
    ORDERED_TIER_IDS,
    TIER_REGISTRY,
    MemoryTierSpec,
    PolarSTEBridge,
    TieredClientCodec,
    compute_exact_tier_memory_accounting,
    select_tier_for_ram,
)
from codecpilot.models import (
    BiFEGOJEPAPredictor,
    ClientDetailRefiner,
    EdgeVideoLatentCODEC,
    FastBiFEGOJEPAPredictor,
    FEGOJEPAPredictor,
    HighResPatchPolarVisionCodec,
    UniversalMoECODEC,
)
from codecpilot.pipeline import (
    EmbeddingStreamingPipeline,
    EncryptedStreamPacket,
    StreamRoundTripMetrics,
)
from codecpilot.stats import (
    bootstrap_ci95,
    jonckheere_terpstra_test,
    orthogonal_polynomial_contrasts,
    run_manova_analysis,
)

__all__ = [
    "__version__",
    # Cryptography & TPM Key Rotation
    "BilateralCryptoCodec",
    "OrthogonalLatentCryptoCodec",
    "SessionKeyManager",
    "quantize_per_concept",
    "sample_haar_orthogonal",
    "sample_per_patch_keys",
    "stiefel_soft_whiten",
    # Equivariant Server Trunks & Client Codecs
    "FEGOJEPAPredictor",
    "BiFEGOJEPAPredictor",
    "FastBiFEGOJEPAPredictor",
    "UniversalMoECODEC",
    "EdgeVideoLatentCODEC",
    "ClientDetailRefiner",
    "HighResPatchPolarVisionCodec",
    # Six-Tier System-Memory Scaling (8-64 GB)
    "MemoryTierSpec",
    "ORDERED_TIER_IDS",
    "PolarSTEBridge",
    "TIER_REGISTRY",
    "TieredClientCodec",
    "compute_exact_tier_memory_accounting",
    "select_tier_for_ram",
    # End-to-End Streaming Pipeline
    "EmbeddingStreamingPipeline",
    "EncryptedStreamPacket",
    "StreamRoundTripMetrics",
    # Statistical Inference
    "bootstrap_ci95",
    "jonckheere_terpstra_test",
    "orthogonal_polynomial_contrasts",
    "run_manova_analysis",
]

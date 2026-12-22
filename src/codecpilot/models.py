"""Model registry grouping equivariant server trunks and client-side codecs."""

from __future__ import annotations

from codecpilot.bifego import BiFEGOJEPAPredictor, FastBiFEGOJEPAPredictor
from codecpilot.memory_tiers import PolarSTEBridge, TieredClientCodec
from codecpilot.vision import ClientDetailRefiner, HighResPatchPolarVisionCodec
from codecpilot.fego import FEGOJEPAPredictor
from codecpilot.moe import UniversalMoECODEC
from codecpilot.video import EdgeVideoLatentCODEC

__all__ = [
    # Zero-decryption equivariant server trunks
    "FEGOJEPAPredictor",
    "BiFEGOJEPAPredictor",
    "FastBiFEGOJEPAPredictor",
    # Client-side codecs & post-decoding refiners
    "UniversalMoECODEC",
    "EdgeVideoLatentCODEC",
    "PolarSTEBridge",
    "TieredClientCodec",
    "ClientDetailRefiner",
    "HighResPatchPolarVisionCodec",
]

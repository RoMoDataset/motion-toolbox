"""RoMo Hands (NeurIPS 2026) standalone benchmark evaluation suite."""

from .metrics import evaluate_physical_metrics, evaluate_semantic_metrics
from .normalization import (
    ESSENTIAL_HAND_DIM,
    ESSENTIAL_HAND_INDICES,
    FeatureType,
    FeatureTypeMask,
    denormalize_hand_393,
    normalize_hand_393,
    select_essential_hand,
)
from .tmr_model import HandTMREvaluator

__all__ = [
    "ESSENTIAL_HAND_DIM",
    "ESSENTIAL_HAND_INDICES",
    "FeatureType",
    "FeatureTypeMask",
    "HandTMREvaluator",
    "denormalize_hand_393",
    "evaluate_physical_metrics",
    "evaluate_semantic_metrics",
    "normalize_hand_393",
    "select_essential_hand",
]

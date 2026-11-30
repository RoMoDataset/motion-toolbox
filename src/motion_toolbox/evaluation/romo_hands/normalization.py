"""Type-aware normalization and 201-D essential feature selection for RoMo Hands.

Matches the exact preprocessing used to train and evaluate the canonical
RoMo Hands TMR evaluator (Section 3.3 and Appendix B of the NeurIPS 2026 paper):

393-D bimanual hand representation (R_hand):
    [0:2]     root XZ velocity (heading-aligned)        -> GAUSSIAN_CLIPPED (±5σ)
    [2]       root height (absolute world y)            -> GAUSSIAN
    [3]       heading 6D[0] (cos ψ)                     -> CYCLIC (identity)
    [4]       heading 6D[1] (const 0)                   -> CONSTANT (zeroed)
    [5]       heading 6D[2] (sin ψ)                     -> CYCLIC (identity)
    [6:9]     heading 6D[3..5] (const 0, 1, 0)          -> CONSTANT (zeroed)
    [9:105]   joint positions (32 × 3)                  -> GAUSSIAN
    [105:201] joint velocities (32 × 3)                 -> GAUSSIAN_CLIPPED (±5σ)
    [201:393] joint rotations 6D (32 × 6)               -> CYCLIC (identity)

Essential 201-D subset fed to TMR (strips positions [9:105] & velocities [105:201]):
    indices = [0..8] + [201..392]  (9 + 192 = 201 dims)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np
import torch

_EPS = 1e-8

HAND_FULL_DIM = 393
ESSENTIAL_HAND_INDICES: list[int] = list(range(0, 9)) + list(range(201, 393))
ESSENTIAL_HAND_DIM = len(ESSENTIAL_HAND_INDICES)  # 201


class FeatureType(IntEnum):
    GAUSSIAN = 0
    GAUSSIAN_CLIPPED = 1
    CYCLIC = 2
    CONSTANT = 3


@dataclass
class FeatureTypeMask:
    """Per-dimension normalization type tags and clip threshold."""

    types: torch.Tensor  # int8, shape [D]
    clip_sigma: float = 5.0

    @property
    def dim(self) -> int:
        return int(self.types.shape[0])

    def to(self, device: torch.device | str) -> "FeatureTypeMask":
        return FeatureTypeMask(types=self.types.to(device), clip_sigma=self.clip_sigma)

    @classmethod
    def for_hand_393(cls, clip_sigma: float = 5.0) -> "FeatureTypeMask":
        """Canonical 393-D mask: 97 GAUSSIAN, 98 GAUSSIAN_CLIPPED, 194 CYCLIC, 4 CONSTANT."""
        types = torch.full((HAND_FULL_DIM,), int(FeatureType.GAUSSIAN), dtype=torch.int8)
        types[0:2] = int(FeatureType.GAUSSIAN_CLIPPED)
        types[3] = int(FeatureType.CYCLIC)
        types[4] = int(FeatureType.CONSTANT)
        types[5] = int(FeatureType.CYCLIC)
        types[6:9] = int(FeatureType.CONSTANT)
        types[105:201] = int(FeatureType.GAUSSIAN_CLIPPED)
        types[201:393] = int(FeatureType.CYCLIC)
        return cls(types=types, clip_sigma=clip_sigma)

    @classmethod
    def all_gaussian(cls, dim: int) -> "FeatureTypeMask":
        return cls(types=torch.full((dim,), int(FeatureType.GAUSSIAN), dtype=torch.int8))


def _coerce_stats(
    mean: torch.Tensor | np.ndarray,
    std: torch.Tensor | np.ndarray,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean_t = torch.from_numpy(mean) if isinstance(mean, np.ndarray) else mean
    std_t = torch.from_numpy(std) if isinstance(std, np.ndarray) else std
    mean_t = mean_t.float().reshape(-1)
    std_t = std_t.float().reshape(-1)
    if device is not None:
        mean_t = mean_t.to(device)
        std_t = std_t.to(device)
    if dtype is not None:
        mean_t = mean_t.to(dtype)
        std_t = std_t.to(dtype)
    return mean_t, std_t


def normalize_hand_393(
    motion: torch.Tensor,
    mean: torch.Tensor | np.ndarray,
    std: torch.Tensor | np.ndarray,
    *,
    scheme: str = "type_aware",
    clip_sigma: float = 5.0,
) -> torch.Tensor:
    """Normalize raw 393-D hand motions using the RoMo Hands protocol.

    Args:
        motion: Raw unnormalized tensor of shape ``[..., 393]``.
        mean: Dataset ``Mean.npy`` of shape ``[393]``.
        std: Dataset ``Std.npy`` of shape ``[393]``.
        scheme: ``"type_aware"`` (canonical TMR default) or ``"zscore"``.
        clip_sigma: Clamp threshold for ``GAUSSIAN_CLIPPED`` channels (default 5.0).
    """
    if motion.shape[-1] != HAND_FULL_DIM:
        raise ValueError(f"Expected last dim {HAND_FULL_DIM}, got {motion.shape[-1]}")

    mask = (
        FeatureTypeMask.for_hand_393(clip_sigma=clip_sigma)
        if scheme == "type_aware"
        else FeatureTypeMask.all_gaussian(HAND_FULL_DIM)
    )
    mean_t, std_t = _coerce_stats(mean, std, device=motion.device, dtype=motion.dtype)
    types = mask.types.to(motion.device)
    z = (motion - mean_t) / (std_t + _EPS)
    z_clipped = torch.clamp(z, -mask.clip_sigma, mask.clip_sigma)

    g = types == int(FeatureType.GAUSSIAN)
    gc = types == int(FeatureType.GAUSSIAN_CLIPPED)
    k = types == int(FeatureType.CONSTANT)

    out = torch.where(g, z, motion)
    out = torch.where(gc, z_clipped, out)
    out = torch.where(k, torch.zeros_like(motion), out)
    return out


def denormalize_hand_393(
    motion_normed: torch.Tensor,
    mean: torch.Tensor | np.ndarray,
    std: torch.Tensor | np.ndarray,
    *,
    scheme: str = "type_aware",
    clip_sigma: float = 5.0,
) -> torch.Tensor:
    """Inverse of :func:`normalize_hand_393`."""
    if motion_normed.shape[-1] != HAND_FULL_DIM:
        raise ValueError(f"Expected last dim {HAND_FULL_DIM}, got {motion_normed.shape[-1]}")

    mask = (
        FeatureTypeMask.for_hand_393(clip_sigma=clip_sigma)
        if scheme == "type_aware"
        else FeatureTypeMask.all_gaussian(HAND_FULL_DIM)
    )
    mean_t, std_t = _coerce_stats(
        mean, std, device=motion_normed.device, dtype=motion_normed.dtype
    )
    types = mask.types.to(motion_normed.device)
    raw = motion_normed * (std_t + _EPS) + mean_t

    g = types == int(FeatureType.GAUSSIAN)
    gc = types == int(FeatureType.GAUSSIAN_CLIPPED)
    k = types == int(FeatureType.CONSTANT)

    out = torch.where(g, raw, motion_normed)
    out = torch.where(gc, raw, out)
    out = torch.where(k, mean_t.expand_as(motion_normed), out)
    return out


def select_essential_hand(motion: torch.Tensor) -> torch.Tensor:
    """Slice 393-D normalized motion -> 201-D essential features (root 9D + rotations 192D).

    If input is already 201-D, returns it unchanged.
    """
    if motion.shape[-1] == ESSENTIAL_HAND_DIM:
        return motion
    if motion.shape[-1] != HAND_FULL_DIM:
        raise ValueError(
            f"Expected last dim {HAND_FULL_DIM} or {ESSENTIAL_HAND_DIM}, got {motion.shape[-1]}"
        )
    idx = torch.tensor(ESSENTIAL_HAND_INDICES, dtype=torch.long, device=motion.device)
    return torch.index_select(motion, dim=-1, index=idx)

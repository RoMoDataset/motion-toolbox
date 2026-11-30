"""Exact semantic and physical metrics for the RoMo Hands NeurIPS 2026 benchmark.

Semantic metrics (in the frozen TMR joint embedding space):
  - R-Precision @ {1, 2, 3, 5, 10}  (pool of 32, cosine similarity, t2m)
  - MM-Dist (raw L2 & unit-normalized L2)
  - CLIP Score (mean paired cosine similarity in TMR space)
  - FID (computed on L2-normalized motion embeddings)
  - Diversity (computed on unnormalized motion embeddings, S_d = 300)
  - MultiModality (optional, intra-prompt L2 diversity)
  All reported as mean ± 95% CI across 20 replications.

Physical metrics (from 32-joint bimanual positions in R_hand dims [9:105], 30 fps):
  - Inter-hand penetration (depth-sum & frame ratio, threshold = 5 mm)
  - Self-hand penetration (non-adjacent fingertip-to-phalanx proxy, 5 mm)
  - Acceleration (mean ||a||, m/s^2)
  - Intra-hand Jerk (finger-only jerk in per-hand Gram-Schmidt wrist frame, m/s^3)
  - World Jerk (mean ||j|| across all 32 joints, m/s^3)
  - High-Frequency Power Ratio (FFT energy >= 8 Hz / total energy)
  - Bone-length violation rate (MANO template sanity check)
  - Finger flexion mean (wrist-to-tip distance, m)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

POS_SLICE = slice(9, 105)  # 32 joints × 3 in 393-D R_hand
NUM_JOINTS = 32


def ci95(values: np.ndarray | Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(1.96 * arr.std(ddof=1) / np.sqrt(arr.size))


# ---------------------------------------------------------------------------
# Semantic metrics (TMR embedding space)
# ---------------------------------------------------------------------------

def _r_precision_batch(
    motion_embs: torch.Tensor,
    text_embs: torch.Tensor,
    top_k: tuple[int, ...] = (1, 2, 3, 5, 10),
) -> np.ndarray:
    m_n = F.normalize(motion_embs, dim=-1)
    t_n = F.normalize(text_embs, dim=-1)
    sim_t2m = torch.matmul(t_n, m_n.t())  # [T, M]
    ranked = sim_t2m.argsort(dim=1, descending=True)
    gt = torch.arange(motion_embs.size(0), device=ranked.device).unsqueeze(1)
    return np.array([(ranked[:, :k] == gt).any(dim=1).sum().item() for k in top_k], dtype=np.float64)


def compute_fid(real: np.ndarray, gen: np.ndarray, eps: float = 1e-6) -> float:
    mu1, mu2 = np.mean(real, axis=0), np.mean(gen, axis=0)
    s1 = np.cov(real, rowvar=False) + np.eye(real.shape[1]) * eps
    s2 = np.cov(gen, rowvar=False) + np.eye(gen.shape[1]) * eps
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        covmean, _ = linalg.sqrtm((s1 + np.eye(s1.shape[0]) * eps).dot(s2 + np.eye(s2.shape[0]) * eps), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return max(0.0, float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean)))


def compute_diversity(embs: np.ndarray, times: int = 300, rng: np.random.Generator | None = None) -> float:
    n = embs.shape[0]
    if n < 2:
        return 0.0
    k = min(times, n // 2)
    gen = rng if rng is not None else np.random.default_rng()
    idx1 = gen.choice(n, k, replace=False)
    idx2 = gen.choice(n, k, replace=False)
    return float(np.linalg.norm(embs[idx1] - embs[idx2], axis=1).mean())


def evaluate_semantic_metrics(
    real_motion_embs: torch.Tensor,
    gen_motion_embs: torch.Tensor,
    text_embs: torch.Tensor,
    *,
    num_replications: int = 20,
    pool_size: int = 32,
    diversity_times: int = 300,
    top_k: tuple[int, ...] = (1, 2, 3, 5, 10),
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 20-replication pool-of-32 RoMo Hands semantic evaluation protocol."""
    real_m = real_motion_embs.detach().cpu().float()
    gen_m = gen_motion_embs.detach().cpu().float()
    txt = text_embs.detach().cpu().float()
    n = gen_m.size(0)
    if real_m.size(0) != n or txt.size(0) != n:
        raise ValueError(f"Mismatched counts: real={real_m.size(0)}, gen={n}, text={txt.size(0)}")

    real_fid_all = F.normalize(real_m, dim=-1)
    gen_fid_all = F.normalize(gen_m, dim=-1)
    txt_norm_all = F.normalize(txt, dim=-1)

    rep_rp, rep_clip, rep_mmd_raw, rep_mmd_norm = [], [], [], []
    rep_div_r, rep_div_g = [], []

    eff_pool = min(pool_size, n)
    # Mean and covariance over all n points are invariant to permutation, so compute FID once
    fid_val = compute_fid(real_fid_all.numpy(), gen_fid_all.numpy())

    for rep in range(num_replications):
        rng = np.random.default_rng(seed + rep)
        perm = rng.permutation(n)

        rp_sum = np.zeros(len(top_k), dtype=np.float64)
        clip_sum = 0.0
        mmd_raw_sum = 0.0
        mmd_norm_sum = 0.0
        counted = 0

        for s in range(0, n - eff_pool + 1, eff_pool):
            idx = perm[s : s + eff_pool]
            gm_b = gen_m[idx]
            tx_b = txt[idx]
            gm_bn = gen_fid_all[idx]
            tx_bn = txt_norm_all[idx]

            rp_sum += _r_precision_batch(gm_b, tx_b, top_k=top_k)
            clip_sum += float((gm_bn * tx_bn).sum(dim=-1).sum().item())
            mmd_raw_sum += float(torch.linalg.norm(gm_b - tx_b, dim=-1).sum().item())
            mmd_norm_sum += float(torch.linalg.norm(gm_bn - tx_bn, dim=-1).sum().item())
            counted += eff_pool

        denom = max(counted, 1)
        rep_rp.append(rp_sum / denom)
        rep_clip.append(clip_sum / denom)
        rep_mmd_raw.append(mmd_raw_sum / denom)
        rep_mmd_norm.append(mmd_norm_sum / denom)

        rep_div_r.append(compute_diversity(real_m[perm].numpy(), diversity_times, rng=rng))
        rep_div_g.append(compute_diversity(gen_m[perm].numpy(), diversity_times, rng=rng))

    rp_arr = np.asarray(rep_rp)
    return {
        "n_samples": int(n),
        "num_replications": int(num_replications),
        "pool_size": int(eff_pool),
        "r_precision": {f"R@{k}": float(rp_arr[:, i].mean()) for i, k in enumerate(top_k)},
        "r_precision_ci": {f"R@{k}": ci95(rp_arr[:, i]) for i, k in enumerate(top_k)},
        "mm_dist_norm": float(np.mean(rep_mmd_norm)),
        "mm_dist_norm_ci": ci95(rep_mmd_norm),
        "mm_dist_raw": float(np.mean(rep_mmd_raw)),
        "mm_dist_raw_ci": ci95(rep_mmd_raw),
        "clip_score": float(np.mean(rep_clip)),
        "clip_score_ci": ci95(rep_clip),
        "fid": float(fid_val),
        "fid_ci": 0.0,
        "diversity_gen": float(np.mean(rep_div_g)),
        "diversity_gen_ci": ci95(rep_div_g),
        "diversity_real": float(np.mean(rep_div_r)),
        "diversity_real_ci": ci95(rep_div_r),
    }


# ---------------------------------------------------------------------------
# Physical metrics (from 32-joint bimanual positions [T, 32, 3], 30 fps)
# ---------------------------------------------------------------------------

def extract_positions_from_393(motion_393: np.ndarray) -> np.ndarray:
    """Extract canonical 32-joint positions ``(T, 32, 3)`` from raw 393-D motion."""
    arr = np.asarray(motion_393, dtype=np.float32)
    return arr[..., POS_SLICE].reshape(*arr.shape[:-1], NUM_JOINTS, 3)


def _build_wrist_frames(hand_pos: np.ndarray) -> np.ndarray:
    """Gram-Schmidt right-handed wrist basis from wrist(0), index_mcp(1), middle_mcp(4)."""
    wrist = hand_pos[:, 0, :]
    x = hand_pos[:, 4, :] - wrist
    y_raw = hand_pos[:, 1, :] - wrist
    eps = 1e-8
    x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)
    y = y_raw - (y_raw * x).sum(axis=-1, keepdims=True) * x
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + eps)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1).astype(np.float32, copy=False)


def compute_physical_metrics_single(positions: np.ndarray, fps: float = 30.0) -> dict[str, float]:
    """Compute all RoMo Hands physical plausibility metrics on one ``(T, 32, 3)`` clip."""
    pos = np.asarray(positions, dtype=np.float32)
    T, J, _ = pos.shape
    dt = 1.0 / fps

    # 1. Inter-hand penetration (threshold 5 mm)
    thresh = 0.005
    left, right = pos[:, :16, :], pos[:, 16:, :]
    dists = np.linalg.norm(left[:, :, None, :] - right[:, None, :, :], axis=-1)
    inter_depth = np.maximum(0.0, thresh - dists).sum(axis=(1, 2))
    inter_pen_ratio = float((inter_depth > 0).mean())
    inter_pen_depth = float(inter_depth.mean())

    # 2. Self-hand penetration (fingertips vs non-adjacent phalanges, 5 mm)
    tip_indices = (3, 6, 9, 12, 15)
    non_adjacent = {(0, 2), (0, 3), (1, 3)}
    phalanges = {0: (1, 2, 3), 1: (4, 5, 6), 2: (7, 8, 9), 3: (10, 11, 12), 4: (13, 14, 15)}
    self_depth = np.zeros(T, dtype=np.float32)
    for off in (0, 16):
        for fid, tip_j in enumerate(tip_indices):
            tip = pos[:, off + tip_j, :]
            for other_fid in range(5):
                if other_fid == fid:
                    continue
                if (min(fid, other_fid), max(fid, other_fid)) not in non_adjacent:
                    continue
                other_pts = pos[:, [off + j for j in phalanges[other_fid]], :]
                d = np.linalg.norm(tip[:, None, :] - other_pts, axis=-1).min(axis=-1)
                self_depth += np.maximum(0.0, thresh - d)
    self_pen_ratio = float((self_depth > 0).mean())

    # 3. Acceleration (m/s^2) & World Jerk (m/s^3)
    if T >= 3:
        vel = np.diff(pos, axis=0) / dt
        acc = np.diff(vel, axis=0) / dt
        accel_mean = float(np.linalg.norm(acc, axis=-1).mean())
    else:
        accel_mean = 0.0

    if T >= 4:
        world_jerk = float(np.linalg.norm(np.diff(acc, axis=0) / dt, axis=-1).mean())
    else:
        world_jerk = 0.0

    # 4. Intra-hand Jerk (finger-only jerk in per-hand Gram-Schmidt wrist frame, m/s^3)
    if T >= 4:
        local = np.zeros_like(pos)
        for off in (0, 16):
            h = pos[:, off : off + 16, :]
            rel = h - h[:, 0:1, :]
            R = _build_wrist_frames(h)
            local[:, off : off + 16, :] = np.einsum("tij,tnj->tni", R.transpose(0, 2, 1), rel)
        l_jerk = np.diff(np.diff(np.diff(local, axis=0) / dt, axis=0) / dt, axis=0) / dt
        finger_mask = np.ones(J, dtype=bool)
        finger_mask[0] = False
        finger_mask[16] = False
        intra_jerk = float(np.linalg.norm(l_jerk[:, finger_mask, :], axis=-1).mean())
    else:
        intra_jerk = 0.0

    # 5. High-frequency power ratio (FFT >= 8 Hz)
    if T >= 4:
        t_idx = np.arange(T, dtype=np.float32)
        flat = pos.reshape(T, -1)
        coeffs = np.polyfit(t_idx, flat, deg=1)
        detrended = (flat - (coeffs[0][None] * t_idx[:, None] + coeffs[1][None])).reshape(T, J, 3)
        spec = np.fft.rfft(detrended, axis=0)
        power = (spec.conj() * spec).real
        freqs = np.fft.rfftfreq(T, d=dt)
        hf_power = float((power[freqs >= 8.0].sum(axis=0) / (power.sum(axis=0) + 1e-12)).mean())
    else:
        hf_power = 0.0

    # 6. Bone-length violation rate (MANO sanity check) & finger flexion
    violations = np.zeros((T, J), dtype=np.float32)
    flex_dists = []
    for off in (0, 16):
        wrist = pos[:, off, :]
        for fs in range(1, 16, 3):
            p1, p2, p3 = pos[:, off + fs], pos[:, off + fs + 1], pos[:, off + fs + 2]
            violations[:, off + fs] = np.linalg.norm(p1 - wrist, axis=-1) > 0.100
            violations[:, off + fs + 1] = np.linalg.norm(p2 - p1, axis=-1) > 0.035
            violations[:, off + fs + 2] = np.linalg.norm(p3 - p2, axis=-1) > 0.030
            flex_dists.append(np.linalg.norm(p3 - wrist, axis=-1))

    return {
        "inter_hand_pen_ratio": inter_pen_ratio,
        "inter_hand_pen_depth_m": inter_pen_depth,
        "self_hand_pen_ratio": self_pen_ratio,
        "acceleration_ms2": accel_mean,
        "intra_hand_jerk_ms3": intra_jerk,
        "world_jerk_ms3": world_jerk,
        "hf_power_ratio": hf_power,
        "bone_length_violation_ratio": float(violations.mean()),
        "finger_flexion_mean_m": float(np.mean(flex_dists)),
    }


def evaluate_physical_metrics(
    motions_393: Sequence[np.ndarray], fps: float = 30.0
) -> dict[str, dict[str, float]]:
    """Aggregate physical metrics across a sequence of raw 393-D motions (mean ± 95% CI)."""
    per_clip = [compute_physical_metrics_single(extract_positions_from_393(m), fps=fps) for m in motions_393]
    keys = list(per_clip[0].keys())
    return {
        k: {
            "mean": float(np.mean([c[k] for c in per_clip])),
            "ci95": ci95([c[k] for c in per_clip]),
        }
        for k in keys
    }

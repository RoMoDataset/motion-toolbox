#!/usr/bin/env python3
"""Standalone RoMo Hands evaluation CLI (semantic TMR + physical plausibility).

Config-driven (YAML) with CLI overrides. Designed to run standalone or inside
`RoMoDataset/motion-toolbox` (`scripts/evaluate_romo_hands.py`).

Examples
--------
1. Verify Ground Truth reproduction against paper Table 3:
    python evaluate.py --config eval_config.yaml --gt-only --verify-gt

2. Evaluate a model's generated 393-D motions (.npz):
    python evaluate.py --config eval_config.yaml --gen-npz outputs/my_model.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Allow running directly from a fresh git clone without `pip install -e .`
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from motion_toolbox.evaluation.romo_hands.metrics import (
    evaluate_physical_metrics,
    evaluate_semantic_metrics,
)
from motion_toolbox.evaluation.romo_hands.normalization import (
    normalize_hand_393,
    select_essential_hand,
)
from motion_toolbox.evaluation.romo_hands.tmr_model import HandTMREvaluator

# Published Ground Truth reference bands (Table 3 / Appendix Table 14, uniform L0-L4)
GT_REFERENCE_BANDS: dict[str, tuple[float, float]] = {
    "R@1": (0.55, 0.64),
    "R@3": (0.76, 0.86),
    "FID": (0.0, 0.01),
    "CLIP": (0.56, 0.64),
    "Diversity": (112.0, 126.0),
}


def crop_to_protocol(motion: np.ndarray, min_len: int = 40, max_len: int = 196, unit: int = 4) -> np.ndarray | None:
    """Enforce the paper's 40..196 frame window cropped to a multiple of 4."""
    T = motion.shape[0]
    if T < min_len:
        return None
    T_crop = (min(T, max_len) // unit) * unit
    if T_crop < min_len:
        return None
    return np.asarray(motion[:T_crop], dtype=np.float32)


@torch.no_grad()
def encode_motions_batched(
    evaluator: HandTMREvaluator,
    raw_motions_393: Sequence[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    batch_size: int = 64,
    device: torch.device,
    norm_scheme: str = "type_aware",
    clip_sigma: float = 5.0,
) -> torch.Tensor:
    """Normalize raw 393-D motions -> 201-D essential -> TMR motion embeddings."""
    all_embs = []
    for start in range(0, len(raw_motions_393), batch_size):
        chunk = raw_motions_393[start : start + batch_size]
        max_t = max(m.shape[0] for m in chunk)
        B = len(chunk)

        padded = torch.zeros((B, max_t, 393), dtype=torch.float32, device=device)
        mask = torch.zeros((B, max_t), dtype=torch.bool, device=device)
        for i, m in enumerate(chunk):
            t = m.shape[0]
            padded[i, :t] = torch.from_numpy(m).to(device=device, dtype=torch.float32)
            mask[i, :t] = True

        normed = normalize_hand_393(padded, mean, std, scheme=norm_scheme, clip_sigma=clip_sigma)
        essential = select_essential_hand(normed)
        all_embs.append(evaluator.encode_motion(essential, mask=mask).cpu())
    return torch.cat(all_embs, dim=0)


@torch.no_grad()
def encode_texts_batched(
    evaluator: HandTMREvaluator,
    texts: Sequence[str],
    *,
    batch_size: int = 64,
    device: torch.device,
) -> torch.Tensor:
    all_embs = []
    for start in range(0, len(texts), batch_size):
        all_embs.append(evaluator.encode_text(texts[start : start + batch_size], device=device).cpu())
    return torch.cat(all_embs, dim=0)


def load_npz_bundle(path: Path) -> tuple[list[np.ndarray], list[str], list[np.ndarray] | None]:
    data = np.load(path, allow_pickle=True)
    raw_m = data["motions"]
    lengths = data["lengths"] if "lengths" in data else None
    if raw_m.ndim == 3 and lengths is not None:
        motions = [np.asarray(raw_m[i, : int(lengths[i])], dtype=np.float32) for i in range(len(lengths))]
    elif raw_m.ndim == 3:
        motions = [np.asarray(raw_m[i], dtype=np.float32) for i in range(raw_m.shape[0])]
    else:
        motions = [np.asarray(m, dtype=np.float32) for m in raw_m]

    texts = [str(t) for t in data["texts"]]
    gt_motions = None
    if "gt_motions" in data:
        raw_gt = data["gt_motions"]
        gt_lens = data["gt_lengths"] if "gt_lengths" in data else None
        if raw_gt.ndim == 3 and gt_lens is not None:
            gt_motions = [np.asarray(raw_gt[i, : int(gt_lens[i])], dtype=np.float32) for i in range(len(gt_lens))]
        elif raw_gt.ndim == 3:
            gt_motions = [np.asarray(raw_gt[i], dtype=np.float32) for i in range(raw_gt.shape[0])]
        else:
            gt_motions = [np.asarray(m, dtype=np.float32) for m in raw_gt]
    return motions, texts, gt_motions


def load_litdata_split(
    split_dir: Path,
    *,
    split_ids_file: Path | None = None,
    caption_level: str = "random",
    min_len: int = 40,
    max_len: int = 196,
    unit: int = 4,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[str], list[str]]:
    """Load RoMo-Hands LitData split (e.g. `<root>/test/test`)."""
    from litdata import StreamingDataset

    allowed = None
    if split_ids_file is not None:
        allowed = {line.strip() for line in split_ids_file.read_text().splitlines() if line.strip()}

    ds = StreamingDataset(str(split_dir))
    rng = np.random.default_rng(seed)
    motions, texts, ids = [], [], []
    for sample in ds:
        sid = str(sample["sample_path"])
        if allowed is not None and sid not in allowed:
            continue
        m = crop_to_protocol(np.asarray(sample["motion"], dtype=np.float32), min_len, max_len, unit)
        if m is None:
            continue
        caps = sample["texts"]
        lvl = int(rng.integers(0, len(caps))) if caption_level == "random" else int(caption_level)
        motions.append(m)
        texts.append(str(caps[lvl]))
        ids.append(sid)
        if max_samples is not None and len(motions) >= max_samples:
            break
    return motions, texts, ids


def verify_gt_parity(semantic: dict[str, Any]) -> bool:
    """Check whether GT semantic metrics land within published Table 3 reference bands."""
    observed = {
        "R@1": semantic["r_precision"]["R@1"],
        "R@3": semantic["r_precision"]["R@3"],
        "FID": semantic["fid"],
        "CLIP": semantic["clip_score"],
        "Diversity": semantic["diversity_gen"],
    }
    all_ok = True
    print("  GT Parity Verification (vs. NeurIPS 2026 Table 3):")
    for metric, (lo, hi) in GT_REFERENCE_BANDS.items():
        val = observed[metric]
        ok = lo <= val <= hi
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(f"    [{status}] {metric:<10s}: {val:8.4f}  (expected [{lo}, {hi}])")
    return all_ok


def print_summary(semantic: dict | None, physical: dict | None) -> None:
    print("\n" + "=" * 68)
    print("  RoMo Hands Evaluation Summary")
    print("=" * 68)
    if semantic is not None:
        print(
            f"  Semantic (N={semantic['n_samples']}, {semantic['num_replications']} reps, pool={semantic['pool_size']}):"
        )
        for k, v in semantic["r_precision"].items():
            c = semantic["r_precision_ci"][k]
            print(f"    {k:<12s}: {v * 100:6.2f}% ± {c * 100:.2f}%")
        print(f"    {'MM-Dist(n)':<12s}: {semantic['mm_dist_norm']:6.4f} ± {semantic['mm_dist_norm_ci']:.4f}")
        print(f"    {'MM-Dist(L2)':<12s}: {semantic['mm_dist_raw']:6.2f} ± {semantic['mm_dist_raw_ci']:.2f}")
        print(f"    {'CLIP score':<12s}: {semantic['clip_score']:6.4f} ± {semantic['clip_score_ci']:.4f}")
        print(f"    {'FID':<12s}: {semantic['fid']:6.4f} ± {semantic['fid_ci']:.4f}")
        print(f"    {'Div (Gen)':<12s}: {semantic['diversity_gen']:6.2f} ± {semantic['diversity_gen_ci']:.2f}")
        print(f"    {'Div (GT)':<12s}: {semantic['diversity_real']:6.2f} ± {semantic['diversity_real_ci']:.2f}")
    if physical is not None:
        print("  Physical (30 fps):")
        for k, v in physical.items():
            print(f"    {k:<28s}: {v['mean']:8.4f} ± {v['ci95']:.4f}")
    print("=" * 68 + "\n")


def load_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {"paths": {}, "protocol": {}, "runtime": {}}
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("paths", {})
    cfg.setdefault("protocol", {})
    cfg.setdefault("runtime", {})
    return cfg


def _pick(cli_val: Any, cfg_val: Any, default: Any = None) -> Any:
    if cli_val is not None:
        return cli_val
    if cfg_val is not None:
        return cfg_val
    return default


def _as_path(val: Any) -> Path | None:
    return Path(val) if val else None


def fetch_from_huggingface(
    *,
    tmr_ckpt: Path | None,
    data_root: Path | None,
    evaluator_repo: str = "RoMoDataset/RoMo-Hands-Evaluator",
    dataset_repo: str = "RoMoDataset/RoMo-Hands",
    need_dataset: bool = True,
) -> None:
    """Download TMR weights and (optionally) RoMo-Hands test split from Hugging Face.

    Prints clear instructions if the user has not yet accepted the non-commercial
    CC BY-NC 4.0 gate or authenticated with `huggingface-cli login`.
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    def _gate_help() -> str:
        return (
            "\nAccess denied (gated non-commercial repository). To unlock instant access:\n"
            f"  1. Visit https://huggingface.co/{evaluator_repo} and click 'Agree and access repository'\n"
            f"  2. Visit https://huggingface.co/datasets/{dataset_repo} and click 'Agree and access repository'\n"
            "  3. Authenticate once: `huggingface-cli login` (or export HF_TOKEN=hf_...)\n"
        )

    try:
        if tmr_ckpt is not None and not tmr_ckpt.is_file():
            tmr_ckpt.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Fetch] Downloading {tmr_ckpt.name} from {evaluator_repo}...", flush=True)
            hf_hub_download(
                repo_id=evaluator_repo,
                filename=tmr_ckpt.name,
                local_dir=str(tmr_ckpt.parent),
            )
        if need_dataset and data_root is not None and not (data_root / "Mean.npy").is_file():
            data_root.mkdir(parents=True, exist_ok=True)
            print(f"[Fetch] Downloading test split, stats, and splits from {dataset_repo}...", flush=True)
            snapshot_download(
                repo_id=dataset_repo,
                repo_type="dataset",
                allow_patterns=["test/**", "Mean.npy", "Std.npy", "splits/**"],
                local_dir=str(data_root),
            )
    except (GatedRepoError, HfHubHTTPError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(exc, GatedRepoError) or status in (401, 403):
            raise SystemExit(_gate_help()) from exc
        raise


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate text-to-hand motion models on RoMo Hands.")
    p.add_argument("--config", type=Path, default=None, help="YAML config file (e.g. eval_config.yaml)")
    p.add_argument(
        "--fetch", action="store_true", help="Auto-download missing TMR weights & test split from Hugging Face"
    )
    p.add_argument("--tmr-ckpt", type=Path, default=None)
    p.add_argument("--mean", type=Path, default=None)
    p.add_argument("--std", type=Path, default=None)
    p.add_argument("--gen-npz", type=Path, default=None)
    p.add_argument("--gt-litdata", type=Path, default=None)
    p.add_argument("--split-ids", type=Path, default=None)
    p.add_argument("--gt-only", action="store_true", help="Evaluate GT against GT (Table 3 reference row)")
    p.add_argument("--verify-gt", action="store_true", help="Exit non-zero if GT metrics fall outside Table 3 bands")
    p.add_argument("--caption-level", default=None, choices=["0", "1", "2", "3", "4", "random"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-replications", type=int, default=None)
    p.add_argument("--pool-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-semantic", action="store_true")
    p.add_argument("--skip-physical", action="store_true")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    cp, cpr, crt = cfg["paths"], cfg["protocol"], cfg["runtime"]

    tmr_ckpt = _as_path(_pick(args.tmr_ckpt, cp.get("tmr_ckpt")))
    mean_path = _as_path(_pick(args.mean, cp.get("mean_path")))
    std_path = _as_path(_pick(args.std, cp.get("std_path")))
    gen_npz = _as_path(_pick(args.gen_npz, cp.get("gen_npz")))
    gt_litdata = _as_path(_pick(args.gt_litdata, cp.get("gt_litdata_dir")))
    split_ids = _as_path(_pick(args.split_ids, cp.get("split_ids")))
    out_json = _as_path(_pick(args.out_json, cp.get("out_json")))

    caption_level = str(_pick(args.caption_level, cpr.get("caption_level"), "random"))
    min_len = int(cpr.get("min_length", 40))
    max_len = int(cpr.get("max_length", 196))
    unit = int(cpr.get("crop_to_multiple_of", 4))
    norm_scheme = str(cpr.get("normalization_scheme", "type_aware"))
    clip_sigma = float(cpr.get("normalization_clip_sigma", 5.0))
    num_replications = int(_pick(args.num_replications, cpr.get("num_replications"), 20))
    pool_size = int(_pick(args.pool_size, cpr.get("pool_size"), 32))
    diversity_times = int(cpr.get("diversity_times", 300))
    fps = float(cpr.get("fps", 30.0))
    seed = int(_pick(args.seed, cpr.get("seed"), 42))

    raw_dev = _pick(args.device, crt.get("device"), "auto")
    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if raw_dev == "auto" else str(raw_dev)
    batch_size = int(_pick(args.batch_size, crt.get("batch_size"), 64))
    max_samples = _pick(args.max_samples, crt.get("max_samples"), None)
    skip_semantic = bool(args.skip_semantic or crt.get("skip_semantic", False))
    skip_physical = bool(args.skip_physical or crt.get("skip_physical", False))

    if args.fetch:
        data_root = mean_path.parent if mean_path is not None else Path("data/RoMo-Hands")
        fetch_from_huggingface(
            tmr_ckpt=None if skip_semantic else tmr_ckpt,
            data_root=data_root,
            need_dataset=bool(args.gt_only or gt_litdata is not None),
        )

    if args.gt_only:
        if gt_litdata is None:
            raise SystemExit("--gt-only requires gt_litdata_dir in config or --gt-litdata")
        gt_motions, texts, _ = load_litdata_split(
            gt_litdata,
            split_ids_file=split_ids,
            caption_level=caption_level,
            min_len=min_len,
            max_len=max_len,
            unit=unit,
            max_samples=max_samples,
            seed=seed,
        )
        gen_motions = gt_motions
    elif gen_npz is not None:
        raw_gen, raw_texts, raw_gt = load_npz_bundle(gen_npz)
        gen_motions, texts, gt_motions = [], [], ([] if raw_gt is not None else None)
        for i, (m, t) in enumerate(zip(raw_gen, raw_texts)):
            mc = crop_to_protocol(m, min_len, max_len, unit)
            if mc is None:
                continue
            gen_motions.append(mc)
            texts.append(t)
            if gt_motions is not None:
                gc = crop_to_protocol(raw_gt[i], min_len, max_len, unit)
                gt_motions.append(gc if gc is not None else mc)
        if gt_motions is None and gt_litdata is not None:
            gt_motions, _, _ = load_litdata_split(
                gt_litdata,
                split_ids_file=split_ids,
                caption_level=caption_level,
                min_len=min_len,
                max_len=max_len,
                unit=unit,
                max_samples=len(gen_motions),
                seed=seed,
            )
    else:
        raise SystemExit("Provide --gen-npz (or paths.gen_npz in config) or --gt-only")

    results: dict[str, Any] = {}

    if not skip_semantic:
        if not (tmr_ckpt and mean_path and std_path):
            raise SystemExit("Semantic evaluation requires tmr_ckpt, mean_path, and std_path")
        if gt_motions is None:
            raise SystemExit("Semantic FID requires paired gt_motions in gen_npz or gt_litdata_dir")

        device = torch.device(device_str)
        mean = np.load(mean_path)
        std = np.load(std_path)
        print(f"[1/4] Loading TMR evaluator from {tmr_ckpt} on {device}...", flush=True)
        evaluator = HandTMREvaluator.from_checkpoint(str(tmr_ckpt), device=device)

        print(f"[2/4] Encoding {len(gt_motions)} motions...", flush=True)
        real_embs = encode_motions_batched(
            evaluator,
            gt_motions,
            mean,
            std,
            batch_size=batch_size,
            device=device,
            norm_scheme=norm_scheme,
            clip_sigma=clip_sigma,
        )
        gen_embs = (
            real_embs
            if args.gt_only
            else encode_motions_batched(
                evaluator,
                gen_motions,
                mean,
                std,
                batch_size=batch_size,
                device=device,
                norm_scheme=norm_scheme,
                clip_sigma=clip_sigma,
            )
        )
        print(f"[3/4] Encoding {len(texts)} captions with T5 + TMR...", flush=True)
        text_embs = encode_texts_batched(evaluator, texts, batch_size=batch_size, device=device)

        print(f"[4/4] Computing semantic metrics ({num_replications} reps, pool={pool_size})...", flush=True)
        results["semantic"] = evaluate_semantic_metrics(
            real_embs,
            gen_embs,
            text_embs,
            num_replications=num_replications,
            pool_size=pool_size,
            diversity_times=diversity_times,
            seed=seed,
        )

    if not skip_physical:
        print(f"[Physical] Computing 30 fps physical metrics on {len(gen_motions)} clips...", flush=True)
        results["physical"] = evaluate_physical_metrics(gen_motions, fps=fps)

    print_summary(results.get("semantic"), results.get("physical"))

    parity_ok = True
    if args.verify_gt and "semantic" in results:
        parity_ok = verify_gt_parity(results["semantic"])
        results["gt_parity_passed"] = parity_ok

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results to {out_json}")

    if args.verify_gt and not parity_ok:
        sys.exit(2)


if __name__ == "__main__":
    main()

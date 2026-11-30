# RoMo Hands — Evaluation Suite (NeurIPS 2026)

Config-driven, standalone evaluation kit for reproducing the **RoMo Hands** semantic (TMR) and physical plausibility benchmarks on any text-to-hand motion generator. Designed to integrate cleanly into [`RoMoDataset/motion-toolbox`](https://github.com/RoMoDataset/motion-toolbox) while keeping zero dependencies on internal training code.

---

## 1. Quickstart (For Humans)

### Step 1 — Install dependencies
```bash
pip install torch numpy scipy pyyaml transformers sentencepiece protobuf huggingface_hub litdata
```
*(First run also downloads `google/t5-v1_1-base` from Hugging Face for frozen text encoding; on air-gapped clusters, pre-cache it in `HF_HOME`.)*

### Step 2 — Accept non-commercial terms & log in to Hugging Face
Both repos use instant **automatic non-commercial gating (CC BY-NC 4.0)**:
1. Open [`RoMoDataset/RoMo-Hands-Evaluator`](https://huggingface.co/RoMoDataset/RoMo-Hands-Evaluator) and click **Agree and access repository**.
2. Open [`RoMoDataset/RoMo-Hands`](https://huggingface.co/datasets/RoMoDataset/RoMo-Hands) and click **Agree and access repository**.
3. Authenticate once:
   ```bash
   huggingface-cli login   # or: export HF_TOKEN=hf_...
   ```

### Step 3 — Verify Ground Truth reproduction (auto-fetches weights & test split)
```bash
python scripts/evaluate_romo_hands.py --config configs/evaluation/romo_hands.yaml --fetch --gt-only --verify-gt
```
`--fetch` automatically downloads `weights/romo_hands_tmr_eval.pt` (~437 MB) and `data/RoMo-Hands/{test,splits,Mean.npy,Std.npy}` into the paths configured in `configs/evaluation/romo_hands.yaml`, runs the exact 20-replication pool-of-32 protocol on the 17,348 benchmark clips (`splits/benchmark_test.txt`), and verifies that `R@1`, `R@3`, `FID`, `CLIP`, and `Diversity` match the published Ground Truth row of Table 3.

### Step 4 — Evaluate your model
Save your model's **raw (unnormalized) 393-D `R_hand`** generations for the benchmark test prompts as a `.npz` archive with:
- `motions`: `(N,)` object array of `(T_i, 393)` `float32` arrays *(or padded `(N, T_max, 393)` + `lengths`)*
- `texts`: `(N,)` array of conditioning prompt strings
- `gt_motions` *(optional)*: paired raw `(T_i, 393)` GT motions *(if omitted, GT is loaded from `paths.gt_litdata_dir`)*

Then run:
```bash
python scripts/evaluate_romo_hands.py --config configs/evaluation/romo_hands.yaml --gen-npz path/to/my_model_outputs.npz
```

---

## 2. Automated / Agent Reproduction Guide

If you are an automated agent reproducing the RoMo Hands paper results or scoring a new generator, follow these exact invariants:

1. **Input contract:**
   - All motion arrays MUST be **raw (unnormalized)** 393-D `R_hand` (`float32`, 30 fps). Do **not** pre-normalize before calling `scripts/evaluate_romo_hands.py`.
   - `scripts/evaluate_romo_hands.py` handles: (a) filtering to `[40, 196]` frames and cropping to a multiple of 4, (b) 393-D type-aware normalization (`97 GAUSSIAN`, `98 GAUSSIAN_CLIPPED ±5σ`, `194 CYCLIC`, `4 CONSTANT`), and (c) slicing the 201-D `essential_hand` subset (`[0:9] + [201:393]`) for TMR.
2. **Canonical splits:**
   - Headline benchmark (Table 3): `splits/benchmark_test.txt` (`17,348` clips, `caption_level: "random"`).
   - Leakage-free video-disjoint audit (Appendix Table 15): `splits/video_disjoint_test.txt` (`7,679` clips).
3. **Mandatory sanity check before reporting model numbers:**
   - Run `python scripts/evaluate_romo_hands.py --config configs/evaluation/romo_hands.yaml --gt-only --verify-gt`.
   - Confirm exit code `0` (`gt_parity_passed: true` in output JSON). Expected Ground Truth bands (Table 3 / Appendix Table 14):
     - `R@1 ∈ [0.55, 0.64]` (paper: ~0.59)
     - `R@3 ∈ [0.76, 0.86]` (paper: ~0.81)
     - `FID ∈ [0.00, 0.01]` (paper: 0.000)
     - `CLIP ∈ [0.56, 0.64]` (paper: ~0.60)
     - `Diversity ∈ [112.0, 126.0]` (paper: ~120.4)
4. **Machine-readable output:**
   - Results are written to `paths.out_json` with top-level keys `semantic` (`r_precision`, `r_precision_ci`, `mm_dist_norm`, `mm_dist_raw`, `clip_score`, `fid`, `diversity_gen`, `diversity_real`) and `physical` (`inter_hand_pen_ratio`, `inter_hand_pen_depth_m`, `self_hand_pen_ratio`, `acceleration_ms2`, `intra_hand_jerk_ms3`, `world_jerk_ms3`, `hf_power_ratio`, `bone_length_violation_ratio`, `finger_flexion_mean_m`).

---

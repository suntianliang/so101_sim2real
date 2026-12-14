#!/usr/bin/env python3
"""
Open-Loop Dataset & Checkpoint Evaluator for SO-101 SmolVLA (100% Local / Offline).

Evaluates a trained checkpoint directly against held-out or sampled trajectories from the
LeRobot v3 dataset BEFORE running closed-loop MuJoCo rollouts or touching real hardware:
  1. Flow-Matching Training Loss (`flow_loss`) on dataset frames (verifies convergence & detects
     underfitting / NaN weights).
  2. Open-Loop Action Chunk Error vs. Ground-Truth Expert Trajectory:
     - Step-0 MAE / RMSE (degrees) per joint & gripper
     - Full 50-step chunk MAE (degrees) across the prediction horizon
     - Gripper close/open phase accuracy (whether predicted gripper agrees with GT open/closed state)
  3. Supports evaluating multiple checkpoints in `outputs/.../checkpoints/*` (`--sweep-checkpoints`)
     so you can pick the best step checkpoint (not blindly `last`) before downloading ~1.8 GB to Mac mini 4.

Usage on V100 server:
    # Evaluate final checkpoint on 100 sampled frames:
    python eval_openloop.py \
        --dataset-root data/lerobot_so101_mixed \
        --checkpoint outputs/smolvla_so101_sim2real/checkpoints/last/pretrained_model \
        --num-samples 100

    # Sweep all saved step checkpoints (10k, 20k, ..., last) to pick the best one:
    python eval_openloop.py \
        --dataset-root data/lerobot_so101_mixed \
        --checkpoints-root outputs/smolvla_so101_sim2real/checkpoints \
        --sweep-checkpoints --num-samples 60
"""
from __future__ import annotations

import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from so101_adapter import JOINT_NAMES_6, PROJECT_DIR, load_local_smolvla_policy

IMAGE_KEY_FRONT = "observation.images.front"
IMAGE_KEY_WRIST = "observation.images.wrist"


def load_offline_policy_and_processors(ckpt_dir: Path, device: torch.device):
    return load_local_smolvla_policy(ckpt_dir, device=str(device))


def evaluate_single_checkpoint(
    ckpt_dir: Path,
    ds,
    sample_indices: list[int],
    device: torch.device,
) -> dict:
    policy, pre, post = load_offline_policy_and_processors(ckpt_dir, device)
    chunk_size = int(policy.config.chunk_size)
    total_frames = len(ds)

    # Pre-read fast parquet columns (`action` and `episode_index`) so 50-step horizon GT lookup
    # never decodes 50 video frames per sample!
    hf_ds = ds.hf_dataset
    all_ep_idx = np.asarray(hf_ds["episode_index"], dtype=np.int64)
    all_actions = np.stack(hf_ds["action"]).astype(np.float32)

    flow_losses = []
    step0_abs_err_deg = []
    horizon_abs_err_deg = []
    blind_sensitivity_deg = []
    grip_phase_matches = []
    fixed_noise = torch.Generator(device=device).manual_seed(0)
    det_noise = torch.randn((1, chunk_size, int(policy.config.max_action_dim)), generator=fixed_noise, device=device)

    for idx in sample_indices:
        item = ds[int(idx)]
        ep_id = all_ep_idx[idx]

        # Build future 50-step GT action chunk (pad with last frame of same episode if near episode end)
        gt_chunk = np.zeros((chunk_size, 6), dtype=np.float32)
        pad_mask = np.zeros(chunk_size, dtype=bool)
        last_valid = all_actions[idx]
        for k in range(chunk_size):
            f_idx = idx + k
            if f_idx < total_frames and all_ep_idx[f_idx] == ep_id:
                last_valid = all_actions[f_idx]
                gt_chunk[k] = last_valid
            else:
                gt_chunk[k] = last_valid
                pad_mask[k] = True

        raw_batch = {
            IMAGE_KEY_FRONT: item[IMAGE_KEY_FRONT],
            IMAGE_KEY_WRIST: item[IMAGE_KEY_WRIST],
            "observation.state": item["observation.state"],
            "action": torch.from_numpy(gt_chunk).unsqueeze(0),
            "task": item["task"],
        }
        batch = pre(raw_batch)
        batch["actions_id_pad"] = torch.from_numpy(pad_mask).unsqueeze(0).to(device)

        with torch.no_grad():
            # 1) Flow-matching training loss on this frame's 50-step GT action chunk
            loss_val, _ = policy.forward(batch)
            flow_losses.append(float(loss_val.detach().cpu().item()))

            # 2) Open-loop denoised 50-step action chunk prediction (with deterministic noise to measure vision sensitivity!)
            imgs, img_masks = policy.prepare_images(batch)
            state_emb_in = policy.prepare_state(batch)
            pred_norm = policy.model.sample_actions(
                imgs,
                img_masks,
                batch["observation.language.tokens"],
                batch["observation.language.attention_mask"],
                state_emb_in,
                noise=det_noise.clone(),
            )[:, :, :6]
            pred_rad = post(pred_norm).squeeze(0).detach().cpu().numpy()

            # 3) Visual Grounding Check: blank out all camera images (black/-1) with identical state & noise!
            # If `visual_sensitivity_deg` is < 2 deg, the policy memorized a blind proprioceptive trajectory!
            zero_imgs = [torch.full_like(im, -1.0) for im in imgs]
            blind_norm = policy.model.sample_actions(
                zero_imgs,
                img_masks,
                batch["observation.language.tokens"],
                batch["observation.language.attention_mask"],
                state_emb_in,
                noise=det_noise.clone(),
            )[:, :, :6]
            blind_rad = post(blind_norm).squeeze(0).detach().cpu().numpy()
            blind_sensitivity_deg.append(float(np.mean(np.abs(np.rad2deg(pred_rad[:, :5] - blind_rad[:, :5])))))

        valid_len = int(np.sum(~pad_mask))
        err_deg = np.abs(np.rad2deg(pred_rad[:valid_len] - gt_chunk[:valid_len]))
        step0_abs_err_deg.append(err_deg[0])
        horizon_abs_err_deg.append(err_deg.mean(axis=0))

        # Gripper closed vs open agreement at step 0 (threshold 10 deg in sim hinge [-10, 70])
        gt_closed = np.rad2deg(gt_chunk[0, 5]) < 8.0
        pred_closed = np.rad2deg(pred_rad[0, 5]) < 8.0
        grip_phase_matches.append(float(gt_closed == pred_closed))

    step0_mae = np.mean(step0_abs_err_deg, axis=0)
    horizon_mae = np.mean(horizon_abs_err_deg, axis=0)
    summary = {
        "checkpoint": str(ckpt_dir),
        "num_samples": len(sample_indices),
        "mean_flow_loss": round(float(np.mean(flow_losses)), 5),
        "arm_step0_mae_deg": round(float(np.mean(step0_mae[:5])), 3),
        "arm_50step_mae_deg": round(float(np.mean(horizon_mae[:5])), 3),
        "visual_sensitivity_deg": round(float(np.mean(blind_sensitivity_deg)), 2),
        "gripper_step0_mae_deg": round(float(step0_mae[5]), 3),
        "gripper_phase_acc_pct": round(100.0 * float(np.mean(grip_phase_matches)), 1),
        "per_joint_step0_mae_deg": {
            JOINT_NAMES_6[i]: round(float(step0_mae[i]), 3) for i in range(6)
        },
        "per_joint_50step_mae_deg": {
            JOINT_NAMES_6[i]: round(float(horizon_mae[i]), 3) for i in range(6)
        },
    }
    del policy
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Open-loop loss & action-chunk MAE evaluator for SmolVLA")
    p.add_argument("--dataset-root", required=True, help="LeRobot v3 dataset directory")
    p.add_argument("--repo-id", default="local/so101_snack_sim")
    p.add_argument("--checkpoint", default="", help="Single .../pretrained_model directory to evaluate")
    p.add_argument("--checkpoints-root", default="", help="Parent checkpoints/ dir when using --sweep-checkpoints")
    p.add_argument("--sweep-checkpoints", action="store_true", help="Evaluate all saved step checkpoints and rank them")
    p.add_argument("--num-samples", type=int, default=80, help="Number of frames sampled across late/held-out episodes")
    p.add_argument("--tail-ratio", type=float, default=0.15,
                   help="Sample from the last N fraction of dataset frames (default 0.15 = last 15%% episodes)")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--video-backend", default="pyav", choices=["pyav", "torchcodec"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", default="outputs/eval_openloop_summary.json")
    return p.parse_args()


def main():
    args = parse_args()
    dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(dev_str)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.repo_id, root=str(Path(args.dataset_root).expanduser()), video_backend=args.video_backend)
    total = len(ds)
    start_idx = max(0, int(total * (1.0 - np.clip(args.tail_ratio, 0.05, 1.0))))
    rng = np.random.RandomState(args.seed)
    pool = np.arange(start_idx, total)
    chosen = sorted(rng.choice(pool, size=min(args.num_samples, len(pool)), replace=False).tolist())
    print(f"Dataset loaded: total_frames={total} | Evaluating on {len(chosen)} frames from [{start_idx}..{total-1}] on {device}")

    ckpt_list: list[Path] = []
    if args.sweep_checkpoints:
        root_p = Path(args.checkpoints_root).expanduser()
        for sub in sorted(root_p.iterdir()):
            pm = sub / "pretrained_model"
            if pm.is_dir() and sub.name != "last":
                ckpt_list.append(pm)
        if not ckpt_list and (root_p / "last" / "pretrained_model").is_dir():
            ckpt_list.append(root_p / "last" / "pretrained_model")
    else:
        if not args.checkpoint:
            raise ValueError("Provide --checkpoint <pretrained_model_dir> or --sweep-checkpoints --checkpoints-root <dir>")
        ckpt_list.append(Path(args.checkpoint).expanduser())

    reports = []
    for ckpt in ckpt_list:
        print(f"\n--- Evaluating {ckpt} ---")
        rep = evaluate_single_checkpoint(ckpt, ds, chosen, device)
        reports.append(rep)
        print(
            f"  flow_loss={rep['mean_flow_loss']:.5f} | "
            f"arm_step0_MAE={rep['arm_step0_mae_deg']:.2f}° | "
            f"arm_50step_MAE={rep['arm_50step_mae_deg']:.2f}° | "
            f"vision_sensitivity={rep['visual_sensitivity_deg']:.2f}° | "
            f"gripper_phase_acc={rep['gripper_phase_acc_pct']:.1f}%"
        )
        print(f"  per-joint 50-step MAE (deg): {rep['per_joint_50step_mae_deg']}")

    reports.sort(key=lambda r: r["arm_50step_mae_deg"])
    best = reports[0]
    print("\n=== Best Checkpoint by 50-Step Open-Loop Arm MAE ===")
    print(
        f"  {best['checkpoint']}\n"
        f"  flow_loss={best['mean_flow_loss']:.5f}, arm_step0_MAE={best['arm_step0_mae_deg']:.2f}°, "
        f"arm_50step_MAE={best['arm_50step_mae_deg']:.2f}°, gripper_phase_acc={best['gripper_phase_acc_pct']:.1f}%"
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"best_checkpoint": best["checkpoint"], "reports": reports}, indent=2))
    print(f"Saved open-loop report: {out_p}")


if __name__ == "__main__":
    main()

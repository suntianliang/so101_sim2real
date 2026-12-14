#!/usr/bin/env python3
"""
Convert a V100-Finetuned LeRobot SmolVLA Checkpoint to Apple Silicon MLX Bundle (with Parity Verification).

Takes `.../checkpoints/last/pretrained_model` from V100 training and produces a self-contained
Mac mini 4 MLX inference bundle containing:
  - Mixed-precision `model.safetensors` (`bfloat16` VLM/even layers + `float32` state/action/time/cross-attn projections, ~906 MB)
  - `norm_stats.json` extracted directly from `policy_preprocessor_*_normalizer_processor.safetensors`
    and `policy_postprocessor_*_unnormalizer_processor.safetensors` (`state_mean`, `state_std`,
    `action_mean`, `action_std`, plus ordered `image_keys`)
  - `smolvla_mlx.py`, `config.json`, and tokenizer files from `mlx_runtime/`

Optional `--verify` runs a deterministic fixed-noise forward pass comparing PyTorch `SmolVLAPolicy`
against the exported MLX bundle and asserts cosine similarity > 0.999.

Usage:
    python export_to_mlx.py \
        --checkpoint /path/to/pretrained_model \
        --output-dir models/smolvla_so101_mlx \
        --verify
"""
from __future__ import annotations

import json
import shutil
import argparse
import sys
from pathlib import Path

import numpy as np
import mlx.core as mx
from safetensors.torch import load_file

from so101_adapter import PROJECT_DIR, PRIMARY_TASK, load_local_smolvla_policy, sanitize_saved_checkpoints

MLX_TEMPLATE_DIR = PROJECT_DIR / "mlx_runtime"

# Keys kept in fp32 for flow-matching numerical fidelity (all other VLM/expert weights cast to bf16)
FP32_EXACT_KEYS = {
    "model.state_proj.weight",
    "model.state_proj.bias",
    "model.action_in_proj.weight",
    "model.action_in_proj.bias",
    "model.action_out_proj.weight",
    "model.action_out_proj.bias",
    "model.action_time_mlp_in.weight",
    "model.action_time_mlp_in.bias",
    "model.action_time_mlp_out.weight",
    "model.action_time_mlp_out.bias",
    *[f"model.vlm_with_expert.lm_expert.layers.{i}.self_attn.k_proj.weight" for i in range(1, 16, 2)],
    *[f"model.vlm_with_expert.lm_expert.layers.{i}.self_attn.v_proj.weight" for i in range(1, 16, 2)],
}


def find_single(ckpt_dir: Path, pattern: str) -> Path:
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} in {ckpt_dir}")
    return matches[0]


def export_checkpoint(ckpt_dir: Path, out_dir: Path) -> dict:
    # Auto-clean any stale cross-machine paths (`/home/ubuntu/...`, `/tmp/...`) inside the checkpoint JSONs
    sanitize_saved_checkpoints(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["smolvla_mlx.py", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        shutil.copy2(MLX_TEMPLATE_DIR / fn, out_dir / fn)

    # Extract normalizer & unnormalizer stats
    norm_path = find_single(ckpt_dir, "policy_preprocessor_*_normalizer_processor.safetensors")
    unnorm_path = find_single(ckpt_dir, "policy_postprocessor_*_unnormalizer_processor.safetensors")
    norm_st = load_file(str(norm_path))
    unnorm_st = load_file(str(unnorm_path))

    policy_cfg = json.loads((ckpt_dir / "config.json").read_text())
    in_feats = policy_cfg.get("input_features", {})
    image_keys = [k for k, v in in_feats.items() if v.get("type") == "VISUAL"]
    if not image_keys:
        image_keys = ["observation.images.front", "observation.images.wrist"]

    stats = {
        "source_checkpoint": str(ckpt_dir.resolve()),
        "image_keys": image_keys,
        "state_mean": norm_st["observation.state.mean"].float().tolist(),
        "state_std": norm_st["observation.state.std"].float().tolist(),
        "action_mean": unnorm_st["action.mean"].float().tolist(),
        "action_std": unnorm_st["action.std"].float().tolist(),
        "action_min": unnorm_st["action.min"].float().tolist(),
        "action_max": unnorm_st["action.max"].float().tolist(),
        "append_newline_to_task": True,
    }
    (out_dir / "norm_stats.json").write_text(json.dumps(stats, indent=2))

    # Convert weights to mixed bf16/fp32 safetensors for fast MLX execution
    print(f"Loading weights from {ckpt_dir / 'model.safetensors'} ...")
    pt_weights = mx.load(str(ckpt_dir / "model.safetensors"))
    mlx_weights = {
        k: (v.astype(mx.float32) if k in FP32_EXACT_KEYS else v.astype(mx.bfloat16))
        for k, v in pt_weights.items()
    }
    out_model = out_dir / "model.safetensors"
    mx.save_safetensors(str(out_model), mlx_weights)
    print(f"Saved MLX bundle to: {out_dir} ({out_model.stat().st_size / 1e6:.1f} MB)")
    return stats


def verify_parity(ckpt_dir: Path, out_dir: Path, stats: dict) -> None:
    import torch

    sys.path.insert(0, str(out_dir))
    from smolvla_mlx import SmolVLAMLX

    print("Running PyTorch vs MLX numerical parity verification (100% offline/cross-machine safe) ...")
    policy, pre, post = load_local_smolvla_policy(ckpt_dir, device="cpu")

    rng = np.random.RandomState(123)
    imgs_np = [rng.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in stats["image_keys"]]
    state_raw = np.array(stats["state_mean"], dtype=np.float32)
    noise_np = rng.randn(1, 50, 32).astype(np.float32)

    raw_batch = {
        stats["image_keys"][i]: torch.from_numpy(imgs_np[i]).permute(2, 0, 1).float() / 255.0
        for i in range(len(stats["image_keys"]))
    }
    raw_batch["observation.state"] = torch.from_numpy(state_raw)
    raw_batch["task"] = PRIMARY_TASK

    batch = pre(raw_batch)
    with torch.no_grad():
        p_imgs, p_masks = policy.prepare_images(batch)
        pt_norm = policy.model.sample_actions(
            p_imgs,
            p_masks,
            batch["observation.language.tokens"],
            batch["observation.language.attention_mask"],
            policy.prepare_state(batch),
            noise=torch.from_numpy(noise_np),
        )[:, :, :6]
    pt_unnorm = post(pt_norm).squeeze(0).numpy()

    mlx_model = SmolVLAMLX.from_pretrained(out_dir)
    s_mean = np.array(stats["state_mean"], dtype=np.float32)
    s_std = np.where(np.array(stats["state_std"], dtype=np.float32) < 1e-8, 1.0, np.array(stats["state_std"], dtype=np.float32))
    a_mean = np.array(stats["action_mean"], dtype=np.float32)
    a_std = np.where(np.array(stats["action_std"], dtype=np.float32) < 1e-8, 1.0, np.array(stats["action_std"], dtype=np.float32))

    task_mlx = PRIMARY_TASK if PRIMARY_TASK.endswith("\n") else PRIMARY_TASK + "\n"
    state_norm = (state_raw - s_mean) / s_std
    mlx_norm = mlx_model.predict(imgs_np, task_mlx, state_norm, action_dim=6, noise=mx.array(noise_np))
    mlx_unnorm = mlx_norm * a_std + a_mean

    cos = float(np.sum(pt_unnorm * mlx_unnorm) / (np.linalg.norm(pt_unnorm) * np.linalg.norm(mlx_unnorm)))
    max_diff = float(np.max(np.abs(pt_unnorm - mlx_unnorm)))
    print(f"Parity check result: cosine_similarity={cos:.6f}, max_abs_diff={max_diff:.5f} rad")
    if cos < 0.999:
        raise RuntimeError(f"Parity check failed: cosine similarity {cos:.6f} < 0.999")
    print("Parity check PASSED.")


def parse_args():
    p = argparse.ArgumentParser(description="Export V100 SmolVLA checkpoint to Mac mini 4 MLX bundle")
    p.add_argument("--checkpoint", required=True, help="Path to .../checkpoints/last/pretrained_model")
    p.add_argument("--output-dir", default="models/smolvla_so101_mlx")
    p.add_argument("--verify", action="store_true", help="Verify cosine > 0.999 against PyTorch SmolVLAPolicy")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt_dir = Path(args.checkpoint).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    stats = export_checkpoint(ckpt_dir, out_dir)
    if args.verify:
        verify_parity(ckpt_dir, out_dir, stats)


if __name__ == "__main__":
    main()

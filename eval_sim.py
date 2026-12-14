#!/usr/bin/env python3
"""
Closed-Loop MuJoCo Evaluation for SO-101 SmolVLA Policies (Supports both PyTorch & Mac mini 4 MLX).

Evaluates success rate across randomized seeds in `so101_scene.xml` before touching real hardware.

Usage:
    # On V100 (PyTorch checkpoint):
    python eval_sim.py --checkpoint outputs/smolvla_so101_sim2real/checkpoints/last/pretrained_model --backend pt --device cuda --n 50

    # On Mac mini 4 (Exported MLX bundle):
    python eval_sim.py --mlx-dir models/smolvla_so101_mlx --backend mlx --n 20
"""
from __future__ import annotations

import os
import sys
import json
import argparse
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl" if sys.platform.startswith("linux") else "cgl"

import numpy as np
import mujoco

from so101_adapter import (
    DEFAULT_XML_PATH,
    NEUTRAL_HOME_SIM_RAD,
    PRIMARY_TASK,
    SIM_GRIP_CLOSE_RAD,
    SIM_GRIP_OPEN_RAD,
    load_local_smolvla_policy,
)
from goto_pregrasp import SO101Kinematics
from collect_sim_lerobot import (
    FPS,
    IMAGE_H,
    IMAGE_W,
    IMAGE_KEY_FRONT,
    IMAGE_KEY_WRIST,
    build_scene_ids,
    sample_episode_spec,
    apply_domain_randomization,
    sync_renderer_model,
)


class MLXChunkPolicy:
    """Wrapper around exported Mac mini 4 MLX bundle with action-chunk buffering."""

    def __init__(self, mlx_dir: str | Path, n_action_steps: int = 25, deterministic: bool = True):
        mlx_path = Path(mlx_dir).expanduser().resolve()
        sys.path.insert(0, str(mlx_path))
        from smolvla_mlx import SmolVLAMLX

        self.model = SmolVLAMLX.from_pretrained(mlx_path)
        self.stats = json.loads((mlx_path / "norm_stats.json").read_text())
        self.s_mean = np.array(self.stats["state_mean"], dtype=np.float32)
        s_std = np.array(self.stats["state_std"], dtype=np.float32)
        self.s_std = np.where(s_std < 1e-8, 1.0, s_std)
        self.a_mean = np.array(self.stats["action_mean"], dtype=np.float32)
        a_std = np.array(self.stats["action_std"], dtype=np.float32)
        self.a_std = np.where(a_std < 1e-8, 1.0, a_std)
        self.n_action_steps = n_action_steps
        self.deterministic = deterministic
        self.queue: list[np.ndarray] = []

    def reset(self) -> None:
        self.queue.clear()

    def select_action(self, front_rgb: np.ndarray, wrist_rgb: np.ndarray, state_rad: np.ndarray, task: str) -> np.ndarray:
        if not self.queue:
            prompt = task if task.endswith("\n") else task + "\n"
            s_norm = (np.asarray(state_rad, dtype=np.float32) - self.s_mean) / self.s_std
            noise = None
            if self.deterministic:
                import mlx.core as mx

                noise = mx.zeros((1, 50, 32), dtype=mx.float32)
            chunk_norm = self.model.predict([front_rgb, wrist_rgb], prompt, s_norm, action_dim=6, noise=noise)
            chunk_rad = chunk_norm * self.a_std + self.a_mean
            self.queue = [chunk_rad[i] for i in range(min(self.n_action_steps, len(chunk_rad)))]
        return self.queue.pop(0)


def parse_args():
    p = argparse.ArgumentParser(description="Closed-loop MuJoCo evaluation for SO-101 SmolVLA")
    p.add_argument("--backend", choices=["pt", "mlx"], default="mlx")
    p.add_argument("--checkpoint", default="", help="PyTorch pretrained_model path (when --backend pt)")
    p.add_argument("--mlx-dir", default="models/smolvla_so101_mlx", help="Exported MLX bundle dir (when --backend mlx)")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    p.add_argument("--mode", choices=["snack", "mixed", "multi"], default="snack")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--max-steps", type=int, default=380)
    p.add_argument("--action-horizon", type=int, default=35)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--out-json", default="outputs/eval_sim_summary.json")
    return p.parse_args()


def main():
    args = parse_args()

    pt_runner = None
    mlx_runner = None
    if args.backend == "mlx":
        mlx_runner = MLXChunkPolicy(args.mlx_dir, n_action_steps=args.action_horizon, deterministic=(not args.stochastic))
    else:
        import torch
        from lerobot.utils.control_utils import predict_action

        dev_str = args.device
        if dev_str == "cuda" and not torch.cuda.is_available():
            dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
        dev = torch.device(dev_str)
        policy, pre, post = load_local_smolvla_policy(args.checkpoint, device=str(dev))
        policy.config.n_action_steps = args.action_horizon
        pt_runner = (policy, pre, post, dev, predict_action)

    kin = SO101Kinematics(DEFAULT_XML_PATH)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    ctx = build_scene_ids(model)
    render_model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    renderer = mujoco.Renderer(render_model, height=IMAGE_H, width=IMAGE_W)

    steps_per_frame = max(1, int(round(1.0 / (model.opt.timestep * FPS))))
    results = []

    for ep in range(args.n):
        ep_seed = args.seed + ep
        rng = np.random.RandomState(ep_seed)
        spec = sample_episode_spec(rng, mode=args.mode)
        apply_domain_randomization(model, data, ctx, spec, rng)

        # Start from object-agnostic neutral home pose (ZERO target coordinate info in initial qpos!)
        q_home = np.clip(
            NEUTRAL_HOME_SIM_RAD[:5].astype(np.float64) + rng.normal(0.0, np.deg2rad(3.0), size=5),
            model.jnt_range[:5, 0],
            model.jnt_range[:5, 1],
        )
        g_home = float(NEUTRAL_HOME_SIM_RAD[5])
        data.qpos[:5] = q_home
        data.qpos[5] = g_home
        data.ctrl[:5] = q_home
        data.ctrl[5] = g_home
        mujoco.mj_forward(model, data)
        for _ in range(25):
            mujoco.mj_step(model, data)
        sync_renderer_model(model, render_model, renderer)

        if mlx_runner is not None:
            mlx_runner.reset()
        else:
            pt_runner[0].reset()

        cand = ctx["candidates"][spec["kind"]]
        obj_bid = cand["body"]
        box_bid = ctx["box_body"]
        init_z = float(data.xpos[obj_bid][2])
        max_lift = 0.0
        success = False

        for step in range(args.max_steps):
            state = data.qpos[:6].astype(np.float32).copy()
            renderer.update_scene(data, camera=ctx["front_cam"])
            img_f = renderer.render().copy()
            renderer.update_scene(data, camera=ctx["wrist_cam"])
            img_w = renderer.render().copy()

            if mlx_runner is not None:
                act = mlx_runner.select_action(img_f, img_w, state, spec["task"])
            else:
                policy, pre, post, dev, predict_fn = pt_runner
                obs = {IMAGE_KEY_FRONT: img_f, IMAGE_KEY_WRIST: img_w, "observation.state": state}
                a_t = predict_fn(obs, policy, dev, pre, post, use_amp=(dev.type == "cuda"), task=spec["task"], robot_type="so101")
                act = np.asarray(a_t.squeeze(0).detach().cpu(), dtype=np.float32).reshape(-1)[:6]

            data.ctrl[:5] = np.clip(act[:5], model.jnt_range[:5, 0], model.jnt_range[:5, 1])
            data.ctrl[5] = float(np.clip(act[5], SIM_GRIP_CLOSE_RAD, SIM_GRIP_OPEN_RAD))
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            obj_p = data.xpos[obj_bid]
            box_p = data.xpos[box_bid]
            max_lift = max(max_lift, float(obj_p[2] - init_z))
            dxy = obj_p[:2] - box_p[:2]
            cy, sy = np.cos(spec["box_yaw"]), np.sin(spec["box_yaw"])
            lx = dxy[0] * cy + dxy[1] * sy
            ly = -dxy[0] * sy + dxy[1] * cy
            if max_lift > 0.035 and abs(lx) < 0.062 and abs(ly) < 0.052 and 0.004 < obj_p[2] < 0.115:
                success = True
                break

        results.append(
            {
                "episode": ep,
                "seed": ep_seed,
                "kind": spec["kind"],
                "task": spec["task"],
                "success": success,
                "steps": step + 1,
                "max_lift_m": round(max_lift, 4),
            }
        )
        print(f"[{ep+1}/{args.n}] seed={ep_seed} success={success} lift={max_lift*100:.1f}cm steps={step+1} task={spec['task']!r}")

    n_ok = sum(int(r["success"]) for r in results)
    rate = 100.0 * n_ok / max(1, len(results))
    print(f"\n=== Sim Closed-Loop Summary: {n_ok}/{len(results)} ({rate:.1f}%) ===")
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"success_rate": rate, "n": len(results), "results": results}, indent=2))
    print(f"Saved report: {out_p}")


if __name__ == "__main__":
    main()

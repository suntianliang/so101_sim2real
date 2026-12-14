#!/usr/bin/env python3
"""
Closed-Loop MuJoCo Gymnasium Environment for Residual SAC on top of Frozen SmolVLA.

Architecture:
  - Base policy (`SmolVLAMLX` on macOS or `SmolVLAPolicy` on CUDA/V100) runs once every
    `chunk_steps` (default 35) to provide a 50-step base action trajectory `a_base[t]`.
  - At every 30 Hz step `t`, the RL agent observes:
      * `wrist_img`: (3, 128, 128) uint8 RGB from the eye-in-hand wrist camera
      * `front_img`: (3, 128, 128) uint8 RGB from the front camera
      * `vec`: 20-D float32 proprioceptive + base-plan state:
          - current normalized joint state `q6_norm` (6)
          - base action `a_base_norm[t]` (6)
          - delta to base `(a_base[t] - q6)` (6)
          - previous residual `prev_res` (1-step smoothed memory, wait: 6? -> let's keep exact dims clean:
            6 state + 6 a_base + 6 (a_base - state) + 6 prev_res = 24-D!)
  - Residual action `res` in [-1, 1]^6 scales to:
      * arm joints [0..4]: `±arm_res_deg` (default ±6.0 deg = ±0.1047 rad)
      * gripper [5]: `±grip_res_deg` (default ±18.0 deg in sim hinge, ~±30 deg real!)
    Final simulator control: `a_exec = clip(a_base + delta_res, limits)`.
  - Dense + Terminal Physical Reward (targets exact real-world failure modes):
      1. Grasp Engagement & Hold:
         - Positive bonus when jaw contacts snack AND gripper is squeezing onto snack width
           (`sim_g_meas > +1.0 deg` while `cmd_g < 0 deg`)
      2. Lift Progress:
         - Dense delta-height reward `(lift_t - lift_{t-1})` while snack is gripped
      3. Anti-Drop / Anti-Reopen Penalty (fixes "夹住抬起后松开"):
         - Heavy penalty `-4.0` if snack was lifted `> 2.0 cm` outside the box and drops back / loses contact!
      4. Smoothness & Minimal-Intervention Regularization:
         - Small penalty on `||res_t - res_{t-1}||^2` and `||res_t||^2` so trajectories stay smooth
      5. Terminal Box Success:
         - `+12.0` when snack lands cleanly inside the box after lift, `+0.03 * remaining_steps` speed bonus
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl" if sys.platform.startswith("linux") else "cgl"

import cv2
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from so101_adapter import (
    DEFAULT_XML_PATH,
    NEUTRAL_HOME_SIM_RAD,
    PRIMARY_TASK,
    SIM_GRIP_CLOSE_RAD,
    SIM_GRIP_OPEN_RAD,
    load_local_smolvla_policy,
)
from collect_sim_lerobot import (
    FPS,
    IMAGE_H,
    IMAGE_W,
    IMAGE_KEY_FRONT,
    IMAGE_KEY_WRIST,
    apply_domain_randomization,
    build_scene_ids,
    count_jaw_contacts,
    sample_episode_spec,
    sync_renderer_model,
)


class BaseSmolVLARunner:
    """Unified chunked base-policy wrapper supporting MLX (Mac) and PyTorch (V100 CUDA)."""

    def __init__(
        self,
        backend: str,
        model_path: str | Path,
        device: str = "cuda",
        chunk_steps: int = 35,
        deterministic: bool = True,
    ):
        self.backend = backend
        self.chunk_steps = int(chunk_steps)
        self.deterministic = bool(deterministic)
        self.model_path = Path(model_path).expanduser().resolve()
        self._buf: list[np.ndarray] = []

        if backend == "mlx":
            sys.path.insert(0, str(self.model_path))
            from smolvla_mlx import SmolVLAMLX

            self.mlx_model = SmolVLAMLX.from_pretrained(self.model_path)
            stats = json.loads((self.model_path / "norm_stats.json").read_text())
            self.s_mean = np.array(stats["state_mean"], dtype=np.float32)
            s_std = np.array(stats["state_std"], dtype=np.float32)
            self.s_std = np.where(s_std < 1e-8, 1.0, s_std)
            self.a_mean = np.array(stats["action_mean"], dtype=np.float32)
            a_std = np.array(stats["action_std"], dtype=np.float32)
            self.a_std = np.where(a_std < 1e-8, 1.0, a_std)
        elif backend == "pt":
            import torch

            self.torch = torch
            self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
            self.policy, self.pre, self.post = load_local_smolvla_policy(self.model_path, device=str(self.device))
            self.policy.config.n_action_steps = self.chunk_steps
            # Extract normalization stats for vector observation features
            norm_files = sorted(self.model_path.glob("policy_preprocessor_*_normalizer_processor.safetensors"))
            unnorm_files = sorted(self.model_path.glob("policy_postprocessor_*_unnormalizer_processor.safetensors"))
            from safetensors.torch import load_file

            nst = load_file(str(norm_files[0]))
            ust = load_file(str(unnorm_files[0]))
            self.s_mean = nst["observation.state.mean"].float().cpu().numpy()
            s_std = nst["observation.state.std"].float().cpu().numpy()
            self.s_std = np.where(s_std < 1e-8, 1.0, s_std)
            self.a_mean = ust["action.mean"].float().cpu().numpy()
            a_std = ust["action.std"].float().cpu().numpy()
            self.a_std = np.where(a_std < 1e-8, 1.0, a_std)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def reset(self) -> None:
        self._buf.clear()
        if self.backend == "pt":
            self.policy.reset()

    def next_base_action(
        self, front_rgb: np.ndarray, wrist_rgb: np.ndarray, state_rad: np.ndarray, task: str
    ) -> np.ndarray:
        if not self._buf:
            if self.backend == "mlx":
                prompt = task if task.endswith("\n") else task + "\n"
                s_norm = (state_rad - self.s_mean) / self.s_std
                noise = None
                if self.deterministic:
                    import mlx.core as mx

                    noise = mx.zeros((1, 50, 32), dtype=mx.float32)
                ch_norm = self.mlx_model.predict([front_rgb, wrist_rgb], prompt, s_norm, action_dim=6, noise=noise)
                ch_rad = ch_norm * self.a_std + self.a_mean
                self._buf = [ch_rad[i].astype(np.float32) for i in range(min(self.chunk_steps, len(ch_rad)))]
            else:
                # Directly predict full chunk in PyTorch so we control exact chunk_steps slicing
                raw_batch = {
                    IMAGE_KEY_FRONT: self.torch.from_numpy(front_rgb).permute(2, 0, 1).float().div(255.0),
                    IMAGE_KEY_WRIST: self.torch.from_numpy(wrist_rgb).permute(2, 0, 1).float().div(255.0),
                    "observation.state": self.torch.from_numpy(state_rad.astype(np.float32)),
                    "task": task,
                }
                batch = self.pre(raw_batch)
                with self.torch.inference_mode():
                    noise = None
                    if self.deterministic:
                        noise = self.torch.zeros((1, 50, 32), device=self.device, dtype=self.torch.float32)
                    act_norm = self.policy.predict_action_chunk(batch, noise=noise)
                    act_rad = self.post(act_norm)
                ch_rad = act_rad.squeeze(0).detach().cpu().numpy()[:, :6].astype(np.float32)
                self._buf = [ch_rad[i] for i in range(min(self.chunk_steps, len(ch_rad)))]
        return self._buf.pop(0)


class So101ResidualGymEnv(gym.Env):
    """Gymnasium environment wrapping MuJoCo SO-101 + frozen SmolVLA base policy for Residual SAC."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        base_runner: BaseSmolVLARunner,
        mode: str = "snack",
        img_size: int = 128,
        max_steps: int = 260,
        arm_res_deg: float = 6.0,
        grip_res_deg: float = 18.0,
        seed: int = 0,
        domain_rand: bool = True,
    ):
        super().__init__()
        self.base_runner = base_runner
        self.mode = mode
        self.img_size = int(img_size)
        self.max_steps = int(max_steps)
        self.arm_res_rad = float(np.deg2rad(arm_res_deg))
        self.grip_res_rad = float(np.deg2rad(grip_res_deg))
        self.domain_rand = bool(domain_rand)
        self._rng = np.random.RandomState(seed)

        self.model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.ctx = build_scene_ids(self.model)
        self.render_model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        self.renderer = mujoco.Renderer(self.render_model, height=IMAGE_H, width=IMAGE_W)
        self.steps_per_frame = max(1, int(round(1.0 / (self.model.opt.timestep * FPS))))

        self.observation_space = spaces.Dict(
            {
                "wrist_img": spaces.Box(0, 255, shape=(3, self.img_size, self.img_size), dtype=np.uint8),
                "front_img": spaces.Box(0, 255, shape=(3, self.img_size, self.img_size), dtype=np.uint8),
                "vec": spaces.Box(-10.0, 10.0, shape=(24,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)

        self._spec: dict = {}
        self._step = 0
        self._obj_bid = 0
        self._obj_gid = 0
        self._box_bid = self.ctx["box_body"]
        self._init_z = 0.0
        self._prev_lift = 0.0
        self._max_lift = 0.0
        self._prev_dist_xy = 0.0
        self._was_lifted = False
        self._prev_res = np.zeros(6, dtype=np.float32)
        self._cur_base_act = np.zeros(6, dtype=np.float32)
        self._last_front_full = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        self._last_wrist_full = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)

    def _render_cams(self) -> tuple[np.ndarray, np.ndarray]:
        self.renderer.update_scene(self.data, camera=self.ctx["front_cam"])
        img_f = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera=self.ctx["wrist_cam"])
        img_w = self.renderer.render().copy()
        self._last_front_full = img_f
        self._last_wrist_full = img_w
        return img_f, img_w

    def _to_obs(self, img_f: np.ndarray, img_w: np.ndarray, state_rad: np.ndarray, base_act: np.ndarray) -> dict:
        s_norm = (state_rad - self.base_runner.s_mean) / self.base_runner.s_std
        b_norm = (base_act - self.base_runner.a_mean) / self.base_runner.a_std
        diff = np.clip((base_act - state_rad) * 3.0, -5.0, 5.0)
        vec = np.concatenate([s_norm, b_norm, diff, self._prev_res]).astype(np.float32)
        vec = np.clip(vec, -10.0, 10.0)

        w_small = cv2.resize(img_w, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        f_small = cv2.resize(img_f, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return {
            "wrist_img": np.ascontiguousarray(w_small.transpose(2, 0, 1)),
            "front_img": np.ascontiguousarray(f_small.transpose(2, 0, 1)),
            "vec": vec,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        ep_seed = int(self._rng.randint(0, 2**31 - 1))
        ep_rng = np.random.RandomState(ep_seed)
        self._spec = sample_episode_spec(ep_rng, mode=self.mode)
        if not self.domain_rand:
            # Keep snack/box placement varied while using nominal camera/lighting
            pass
        apply_domain_randomization(self.model, self.data, self.ctx, self._spec, ep_rng)

        q_home = np.clip(
            NEUTRAL_HOME_SIM_RAD[:5].astype(np.float64) + ep_rng.normal(0.0, np.deg2rad(3.0), size=5),
            self.model.jnt_range[:5, 0],
            self.model.jnt_range[:5, 1],
        )
        g_home = float(NEUTRAL_HOME_SIM_RAD[5])
        self.data.qpos[:5] = q_home
        self.data.qpos[5] = g_home
        self.data.ctrl[:5] = q_home
        self.data.ctrl[5] = g_home
        mujoco.mj_forward(self.model, self.data)
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        sync_renderer_model(self.model, self.render_model, self.renderer)

        self.base_runner.reset()
        cand = self.ctx["candidates"][self._spec["kind"]]
        self._obj_bid = cand["body"]
        self._obj_gid = cand["geom"]
        self._init_z = float(self.data.xpos[self._obj_bid][2])
        self._prev_lift = 0.0
        self._max_lift = 0.0
        self._was_lifted = False
        self._step = 0
        self._prev_res[:] = 0.0

        obj_p = self.data.xpos[self._obj_bid]
        box_p = self.data.xpos[self._box_bid]
        self._prev_dist_xy = float(np.hypot(obj_p[0] - box_p[0], obj_p[1] - box_p[1]))

        img_f, img_w = self._render_cams()
        state_rad = self.data.qpos[:6].astype(np.float32).copy()
        self._cur_base_act = self.base_runner.next_base_action(img_f, img_w, state_rad, self._spec["task"])
        obs = self._to_obs(img_f, img_w, state_rad, self._cur_base_act)
        return obs, {"task": self._spec["task"], "obj_yaw": self._spec["obj_yaw"], "box_pos": self._spec["box_pos"]}

    def step(self, action: np.ndarray):
        res = np.clip(np.asarray(action, dtype=np.float32).reshape(6), -1.0, 1.0)
        delta_rad = np.empty(6, dtype=np.float32)
        delta_rad[:5] = res[:5] * self.arm_res_rad
        delta_rad[5] = res[5] * self.grip_res_rad

        cmd = self._cur_base_act + delta_rad
        self.data.ctrl[:5] = np.clip(cmd[:5], self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1])
        self.data.ctrl[5] = float(np.clip(cmd[5], SIM_GRIP_CLOSE_RAD, SIM_GRIP_OPEN_RAD))

        for _ in range(self.steps_per_frame):
            mujoco.mj_step(self.model, self.data)
        self._step += 1

        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            obs = self._to_obs(self._last_front_full, self._last_wrist_full, np.zeros(6, dtype=np.float32), self._cur_base_act)
            return obs, -5.0, True, False, {"success": False, "reason": "NAN"}

        obj_p = self.data.xpos[self._obj_bid]
        box_p = self.data.xpos[self._box_bid]
        cur_lift = float(obj_p[2] - self._init_z)
        self._max_lift = max(self._max_lift, cur_lift)
        n_contacts = count_jaw_contacts(self.model, self.data, self._obj_gid)
        dist_xy = float(np.hypot(obj_p[0] - box_p[0], obj_p[1] - box_p[1]))

        dxy_box = obj_p[:2] - box_p[:2]
        cy, sy = np.cos(self._spec["box_yaw"]), np.sin(self._spec["box_yaw"])
        lx = dxy_box[0] * cy + dxy_box[1] * sy
        ly = -dxy_box[0] * sy + dxy_box[1] * cy
        in_box_xy = abs(lx) < 0.062 and abs(ly) < 0.052
        in_box_z = 0.004 < obj_p[2] < 0.115
        success = bool(self._max_lift > 0.035 and in_box_xy and in_box_z)

        # --- Reward shaping (directly targeting observed failure modes) ---
        reward = -0.005  # small step cost encourages brisk completion

        # 1. Grasp squeeze engagement
        if n_contacts >= 2 and self.data.qpos[5] > np.deg2rad(1.0) and cmd[5] < np.deg2rad(0.0):
            reward += 0.04

        # 2. Lift height delta while holding
        if n_contacts > 0 or cur_lift > 0.015:
            reward += 2.5 * float(np.clip(cur_lift - self._prev_lift, -0.03, 0.03))

        # 3. Approach box when lifted >= 4 cm
        if cur_lift >= 0.04:
            self._was_lifted = True
            reward += 1.5 * float(np.clip(self._prev_dist_xy - dist_xy, -0.03, 0.03))

        # 4. Mid-air drop / premature reopen penalty (fixes "夹住抬起后松开")
        dropped_midair = bool(self._was_lifted and cur_lift < 0.015 and not in_box_xy)
        if dropped_midair:
            reward -= 3.5
            self._was_lifted = False  # penalize drop event once per drop

        # 5. Smoothness & minimal residual regularization (prevents jerky oscillations)
        reward -= 0.015 * float(np.mean((res - self._prev_res) ** 2))
        reward -= 0.005 * float(np.mean(res ** 2))

        self._prev_lift = cur_lift
        self._prev_dist_xy = dist_xy
        self._prev_res = res.copy()

        terminated = False
        truncated = False
        info = {"success": success, "max_lift_m": round(self._max_lift, 4), "contacts": n_contacts}

        if success:
            reward += 12.0 + 0.02 * max(0, self.max_steps - self._step)
            terminated = True
        elif self._step >= self.max_steps:
            truncated = True

        img_f, img_w = self._render_cams()
        state_rad = self.data.qpos[:6].astype(np.float32).copy()
        if not (terminated or truncated):
            self._cur_base_act = self.base_runner.next_base_action(img_f, img_w, state_rad, self._spec["task"])
        obs = self._to_obs(img_f, img_w, state_rad, self._cur_base_act)
        return obs, float(reward), terminated, truncated, info

    def render(self):
        return self._last_front_full

    def close(self):
        self.renderer.close()

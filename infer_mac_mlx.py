#!/usr/bin/env python3
"""
Mac mini 4 Asynchronous 30 Hz Real-Robot Inference & Success-Rate Evaluator (Apple Silicon MLX).

Runs exported SmolVLA MLX bundles on the real SO-101 arm with dual cameras (`front` + `wrist`):
  - Background producer thread computes 50-step MLX action chunks (~315 ms on Mac mini 4)
    whenever the action queue drops below `--buffer-low` (default 12 frames = 400 ms headroom),
    keeping the foreground 30 Hz servo control loop completely non-blocking (< 5 ms/tick).
  - Applies per-tick step clamping (`--max-step-deg`) and EMA low-pass filtering (`--ema-alpha`)
    to prevent servo jerk on STS3215 motors.
  - Supports `--auto-pregrasp` to reset the arm to the exact IK `pre_grasp` pose before each trial,
    and `--num-trials` with interactive Y/N success logging (`outputs/real_eval_results.csv`) to
    verify real-robot success rate directly against your 80% teleop baseline.
  - Supports `--dry-run` (no arm/camera required) to benchmark end-to-end Mac mini 4 latency.

Usage:
    # 1. Dry-run benchmark on Mac mini 4 (no hardware needed):
    python infer_mac_mlx.py --mlx-dir models/smolvla_so101_mlx --dry-run --max-steps 90

    # 2. Check arm status / relax torque:
    python infer_mac_mlx.py --status
    python infer_mac_mlx.py --relax

    # 3. Run 10-trial real-robot evaluation with automatic pre_grasp reset:
    python infer_mac_mlx.py \
        --mlx-dir models/smolvla_so101_mlx \
        --env-cam 0 --wrist-cam 1 \
        --auto-pregrasp --num-trials 10
"""
from __future__ import annotations

import os
import sys
import csv
import json
import time
import argparse
import threading
from collections import deque
from pathlib import Path

import numpy as np

from so101_adapter import (
    DEFAULT_SERIAL_PORT,
    DEFAULT_CALIB_PATH,
    NEUTRAL_HOME_JOINTS_DEG,
    NEUTRAL_HOME_GRIP_DEG,
    PRIMARY_TASK,
    RealArm,
    real_to_sim_state,
    sim_to_real_action,
)
from goto_pregrasp import SO101Kinematics

IMG_W, IMG_H = 640, 360


class DualCameraCapture:
    """OpenCV capture resized to 640x360 (16:9 RGB) matching simulation training frames."""

    def __init__(self, index_or_path: str | int, rotate: int = 0, flip: str = ""):
        import cv2

        self.cv2 = cv2
        src = int(index_or_path) if str(index_or_path).isdigit() else str(index_or_path)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {index_or_path}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.rotate = int(rotate)
        self.flip = flip
        for _ in range(5):
            self.cap.read()

    def read_rgb(self) -> np.ndarray:
        ok, bgr = self.cap.read()
        if not ok:
            raise RuntimeError("Camera frame read failed")
        frame = self.cv2.resize(bgr, (IMG_W, IMG_H), interpolation=self.cv2.INTER_AREA)
        if self.rotate == 90:
            frame = self.cv2.rotate(frame, self.cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            frame = self.cv2.rotate(frame, self.cv2.ROTATE_180)
        elif self.rotate == 270:
            frame = self.cv2.rotate(frame, self.cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.flip == "h":
            frame = frame[:, ::-1]
        elif self.flip == "v":
            frame = frame[::-1]
        return np.ascontiguousarray(frame[..., ::-1])

    def close(self) -> None:
        self.cap.release()


class AsyncMLXInferenceEngine:
    """Background chunk predictor keeping a 30 Hz action buffer fed without stalling control."""

    def __init__(
        self,
        mlx_dir: str | Path,
        chunk_exec_steps: int = 35,
        deterministic: bool = True,
        hook_tilt: float = -0.08,
        grasp_radial_trim_m: float = 0.0,
        min_place_z_m: float = 0.195,
        blend_steps: int = 6,
        clamp_left_roll: bool = True,
    ):
        mlx_path = Path(mlx_dir).expanduser().resolve()
        sys.path.insert(0, str(mlx_path))
        from smolvla_mlx import SmolVLAMLX

        self.model = SmolVLAMLX.from_pretrained(mlx_path)
        stats = json.loads((mlx_path / "norm_stats.json").read_text())
        self.s_mean = np.array(stats["state_mean"], dtype=np.float32)
        s_std = np.array(stats["state_std"], dtype=np.float32)
        self.s_std = np.where(s_std < 1e-8, 1.0, s_std)
        self.a_mean = np.array(stats["action_mean"], dtype=np.float32)
        a_std = np.array(stats["action_std"], dtype=np.float32)
        self.a_std = np.where(a_std < 1e-8, 1.0, a_std)
        self.chunk_exec_steps = chunk_exec_steps
        self.deterministic = deterministic
        self.hook_tilt = float(hook_tilt)
        self.grasp_radial_trim_m = float(grasp_radial_trim_m)
        self.min_place_z_m = float(min_place_z_m)
        self.blend_steps = max(0, int(blend_steps))
        self.clamp_left_roll = bool(clamp_left_roll)
        self.kin = SO101Kinematics() if (
            self.hook_tilt < 0.5 or abs(self.grasp_radial_trim_m) > 1e-5 or self.min_place_z_m > 0.12 or self.clamp_left_roll
        ) else None

        self._lock = threading.Lock()
        self._obs_slot: tuple[np.ndarray, np.ndarray, np.ndarray, str, int] | None = None
        self._action_buf: deque[np.ndarray] = deque()
        self._ready_chunk: tuple[int, np.ndarray] | None = None
        self._last_popped_rad: np.ndarray | None = None
        self._stop = False
        self._busy = False
        self.last_chunk_ms = 0.0
        self._res_actor = None
        self._res_device = None
        self._res_arm_rad = 0.0
        self._res_grip_rad = 0.0
        self._res_img_size = 128
        self._res_s_mean = self.s_mean
        self._res_s_std = self.s_std
        self._res_a_mean = self.a_mean
        self._res_a_std = self.a_std
        self._res_prev = np.zeros(6, dtype=np.float32)
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def load_residual_actor(self, ckpt_path: str | Path) -> None:
        import torch
        from train_residual_sac import ResidualActor

        ckpt = torch.load(str(Path(ckpt_path).expanduser().resolve()), map_location="cpu", weights_only=False)
        cargs = ckpt.get("args", {})
        self._res_arm_rad = float(np.deg2rad(float(cargs.get("arm_res_deg", 6.0))))
        self._res_grip_rad = float(np.deg2rad(float(cargs.get("grip_res_deg", 18.0))))
        self._res_device = torch.device("cpu")
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))
        actor = ResidualActor().to(self._res_device)
        actor.load_state_dict(ckpt["actor"])
        actor.eval()
        self._res_actor = actor
        # Warm up PyTorch CPU residual actor so tick 0 does not incur cold JIT/threadpool latency
        dummy = torch.zeros((1, 3, self._res_img_size, self._res_img_size), dtype=torch.uint8)
        dummy_v = torch.zeros((1, 24), dtype=torch.float32)
        with torch.inference_mode():
            _ = self._res_actor.sample(dummy, dummy, dummy_v, deterministic=True)
        print(
            f"Loaded Residual SAC actor from {ckpt_path} "
            f"(arm_res=±{np.rad2deg(self._res_arm_rad):.1f}°, grip_res=±{np.rad2deg(self._res_grip_rad):.1f}°)"
        )

    def apply_residual_step(
        self, front_rgb: np.ndarray, wrist_rgb: np.ndarray, state_rad: np.ndarray, base_act_rad: np.ndarray
    ) -> np.ndarray:
        if self._res_actor is None:
            return base_act_rad
        import cv2
        import torch

        s_norm = (state_rad - self._res_s_mean) / self._res_s_std
        b_norm = (base_act_rad - self._res_a_mean) / self._res_a_std
        diff = np.clip((base_act_rad - state_rad) * 3.0, -5.0, 5.0)
        vec = np.clip(np.concatenate([s_norm, b_norm, diff, self._res_prev]), -10.0, 10.0).astype(np.float32)

        sz = self._res_img_size
        w_u8 = cv2.resize(wrist_rgb, (sz, sz), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        f_u8 = cv2.resize(front_rgb, (sz, sz), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        with torch.inference_mode():
            wt = torch.from_numpy(np.ascontiguousarray(w_u8)).unsqueeze(0)
            ft = torch.from_numpy(np.ascontiguousarray(f_u8)).unsqueeze(0)
            vt = torch.from_numpy(vec).unsqueeze(0)
            a_t, _ = self._res_actor.sample(wt, ft, vt, deterministic=True)
            res = a_t.squeeze(0).numpy().astype(np.float32)

        self._res_prev = res.copy()
        delta = np.empty(6, dtype=np.float32)
        delta[:5] = res[:5] * self._res_arm_rad
        delta[5] = res[5] * self._res_grip_rad
        return (base_act_rad + delta).astype(np.float32)

    def warmup(self, task: str) -> None:
        dummy_img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        prompt = task if task.endswith("\n") else task + "\n"
        _ = self.model.predict([dummy_img, dummy_img], prompt, np.zeros(6, dtype=np.float32), action_dim=6)

    def clear(self) -> None:
        with self._lock:
            self._obs_slot = None
            self._action_buf.clear()
            self._ready_chunk = None
            self._last_popped_rad = None
            self._res_prev[:] = 0.0

    def buffer_len(self) -> int:
        with self._lock:
            return len(self._action_buf)

    def has_pending_or_ready(self) -> bool:
        with self._lock:
            return self._busy or (self._obs_slot is not None) or (self._ready_chunk is not None)

    def submit_obs_if_idle(
        self, front: np.ndarray, wrist: np.ndarray, state_rad: np.ndarray, task: str, step_idx: int = 0
    ) -> None:
        with self._lock:
            if not self._busy and self._obs_slot is None and self._ready_chunk is None:
                self._obs_slot = (front.copy(), wrist.copy(), state_rad.copy(), task, int(step_idx))

    def pop_action(self, current_step_idx: int = 0) -> np.ndarray | None:
        with self._lock:
            if not self._action_buf and self._ready_chunk is not None:
                snap_step, chunk_rad = self._ready_chunk
                self._ready_chunk = None
                # Slice away steps already elapsed during background inference so we never replay stale poses
                elapsed = max(0, int(current_step_idx) - snap_step)
                start_i = min(elapsed, max(0, len(chunk_rad) - 8))
                end_i = min(len(chunk_rad), start_i + self.chunk_exec_steps)
                sliced = chunk_rad[start_i:end_i].copy()
                # Smooth cosine cross-fade across chunk boundaries to prevent inter-chunk "teleport" jumps
                if self._last_popped_rad is not None and self.blend_steps > 0 and len(sliced) > 0:
                    nb = min(self.blend_steps, len(sliced))
                    for k in range(nb):
                        a = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / (nb + 1)))
                        sliced[k] = (1.0 - a) * self._last_popped_rad + a * sliced[k]
                for row in sliced:
                    self._action_buf.append(row)
            if not self._action_buf:
                return None
            act = self._action_buf.popleft()
            self._last_popped_rad = act.copy()
            return act

    def _loop(self) -> None:
        while not self._stop:
            with self._lock:
                item = self._obs_slot
                if item is not None:
                    self._obs_slot = None
                    self._busy = True
            if item is None:
                time.sleep(0.004)
                continue

            front, wrist, state_rad, task, snap_step = item
            t0 = time.perf_counter()
            prompt = task if task.endswith("\n") else task + "\n"
            s_norm = (state_rad - self.s_mean) / self.s_std
            if self.deterministic:
                import mlx.core as mx

                noise = mx.zeros((1, 50, 32), dtype=mx.float32)
            else:
                noise = None
            chunk_norm = self.model.predict([front, wrist], prompt, s_norm, action_dim=6, noise=noise)
            chunk_rad = chunk_norm * self.a_std + self.a_mean
            if self.kin is not None:
                chunk_rad = self._apply_wrist_hook(chunk_rad)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                self.last_chunk_ms = dt_ms
                # Always pass through _ready_chunk so pop_action applies cosine boundary cross-fading cleanly
                self._ready_chunk = (snap_step, chunk_rad)
                self._busy = False

    def _apply_wrist_hook(self, chunk_rad: np.ndarray) -> np.ndarray:
        """Smooth tabletop wrist-hook leveling + smooth lateral deep-box height floor + smooth left-roll clamp."""
        from scipy.optimize import minimize

        out = chunk_rad.copy()
        q_warm = None
        for i in range(len(out)):
            q5_pred = out[i, :5].astype(np.float64)
            gd = float(np.rad2deg(out[i, 5]))
            mid, fdir, pvec, _ = self.kin.jaw_midpoint_and_axes(q5_pred, gd)
            w_tbl = float(np.clip((0.095 - mid[2]) / 0.055, 0.0, 1.0))
            w_box = (
                float(np.clip((abs(mid[1]) - 0.075) / 0.050, 0.0, 1.0))
                * float(np.clip((mid[2] - 0.115) / 0.040, 0.0, 1.0))
            )

            if w_tbl > 1e-3:
                r_norm = float(np.linalg.norm(mid[:2])) + 1e-9
                r_xy = mid[:2] / r_norm
                rad_tilt = float(fdir[0] * r_xy[0] + fdir[1] * r_xy[1])
                if rad_tilt <= self.hook_tilt and abs(self.grasp_radial_trim_m) < 1e-5:
                    q_warm = None
                else:
                    tgt_mid = mid.copy()
                    tgt_mid[:2] += (w_tbl * self.grasp_radial_trim_m) * r_xy
                    des_tilt = min(rad_tilt, self.hook_tilt)
                    hook_fdir = np.array(
                        [des_tilt * r_xy[0], des_tilt * r_xy[1], -np.sqrt(max(0.1, 1.0 - des_tilt**2))]
                    )
                    des_fdir = (1.0 - w_tbl) * fdir + w_tbl * hook_fdir
                    des_fdir /= float(np.linalg.norm(des_fdir)) + 1e-9
                    seed = q_warm if q_warm is not None else q5_pred

                    def loss_grasp(q5: np.ndarray) -> float:
                        m2, fd2, pv2, _ = self.kin.jaw_midpoint_and_axes(q5, gd)
                        return (
                            300.0 * float(np.sum((m2 - tgt_mid) ** 2))
                            + (8.0 * w_tbl) * float(np.sum((fd2 - des_fdir) ** 2))
                            + 1.5 * (1.0 - float(np.dot(pv2, pvec)) ** 2)
                        )

                    res = minimize(loss_grasp, seed, method="L-BFGS-B", bounds=self.kin.bounds, options={"maxiter": 20})
                    q_hooked = res.x.astype(np.float32)
                    # Keep wrist_flex away from 100° hard stop so Motor 4 does not overheat
                    q_hooked[3] = float(np.clip(q_hooked[3], np.deg2rad(-92.0), np.deg2rad(88.0)))
                    out[i, :5] = q_hooked
                    q_warm = q_hooked.astype(np.float64)
            elif self.min_place_z_m > 0.12 and w_box > 1e-3 and mid[2] < self.min_place_z_m:
                # Smoothly keep wrist/camera_mount above deep box rim only when swinging laterally over side box
                tgt_mid = mid.copy()
                tgt_mid[2] = mid[2] + w_box * (self.min_place_z_m - mid[2])
                seed = q_warm if q_warm is not None else q5_pred

                def loss_box(q5: np.ndarray) -> float:
                    m2, fd2, pv2, _ = self.kin.jaw_midpoint_and_axes(q5, gd)
                    return (
                        300.0 * float(np.sum((m2 - tgt_mid) ** 2))
                        + 4.0 * float(np.sum((fd2 - fdir) ** 2))
                        + 1.5 * (1.0 - float(np.dot(pv2, pvec)) ** 2)
                    )

                res = minimize(loss_box, seed, method="L-BFGS-B", bounds=self.kin.bounds, options={"maxiter": 20})
                q_box = res.x.astype(np.float32)
                q_box[3] = float(np.clip(q_box[3], np.deg2rad(-92.0), np.deg2rad(88.0)))
                out[i, :5] = q_box
                q_warm = q_box.astype(np.float64)
            else:
                q_warm = None

            # Smoothly suppress spurious +90 deg clockwise wrist twist when carrying over LEFT box (-Y < -0.04m)
            if self.clamp_left_roll:
                w_left = (
                    float(np.clip((-0.04 - mid[1]) / 0.05, 0.0, 1.0))
                    * float(np.clip((mid[2] - 0.09) / 0.05, 0.0, 1.0))
                )
                if w_left > 1e-3:
                    clamped_r = float(np.clip(out[i, 4], np.deg2rad(-35.0), np.deg2rad(35.0)))
                    out[i, 4] = float((1.0 - w_left) * out[i, 4] + w_left * clamped_r)
        return out

    def shutdown(self) -> None:
        self._stop = True
        self._worker.join(timeout=2.0)


def parse_args():
    p = argparse.ArgumentParser(description="Mac mini 4 Async 30Hz SO-101 SmolVLA-MLX Inference")
    p.add_argument("--mlx-dir", default="models/smolvla_so101_mlx", help="Exported MLX bundle directory")
    p.add_argument("--task", default=PRIMARY_TASK, help="Language instruction (supports arbitrary trained objects)")
    p.add_argument("--port", default=DEFAULT_SERIAL_PORT)
    p.add_argument("--calib", default=str(DEFAULT_CALIB_PATH))
    p.add_argument("--env-cam", default="0")
    p.add_argument("--wrist-cam", default="1")
    p.add_argument("--wrist-rotate", type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument("--wrist-flip", default="", choices=["", "h", "v"])
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max-steps", type=int, default=440, help="Max steps per trial (440 @ 30Hz = 14.7s)")
    p.add_argument("--chunk-steps", type=int, default=38, help="Steps executed per 50-step chunk (38 commits grasp+lift without hitting V4's t=40..49 reopen tail)")
    p.add_argument("--buffer-low", type=int, default=0, help="Trigger next chunk when buffer <= this (0 = fresh-obs replanning)")
    p.add_argument("--max-step-deg", type=float, default=5.5, help="Max joint change per 30Hz tick (deg) for responsive tracking")
    p.add_argument("--ema-alpha", type=float, default=0.12, help="EMA smoothing weight on previous command [0..0.85]")
    p.add_argument("--blend-steps", type=int, default=4, help="Cosine blend steps across chunk boundaries (prevents teleport jumps)")
    p.add_argument("--auto-home", action="store_true", help="Reset arm to object-agnostic neutral ready pose before trial")
    p.add_argument("--auto-pregrasp", action="store_true", help="Alias for --auto-home (resets to object-agnostic ready pose)")
    p.add_argument("--num-trials", type=int, default=1, help="Number of trials to run and log")
    p.add_argument("--csv-out", default="outputs/real_eval_results.csv")
    p.add_argument("--save-frames", default="", help="Save initial env/wrist RGB frames to directory")
    p.add_argument("--relax", action="store_true", help="Disable servo torque and exit")
    p.add_argument("--status", action="store_true", help="Print current arm joint/gripper state and exit")
    p.add_argument("--stochastic", action="store_true", help="Use random Gaussian flow-matching noise instead of deterministic zero noise")
    p.add_argument("--hook-tilt", type=float, default=1.0, help="Target radial finger tilt near tabletop (<0 hooks wrist toward base; >=1 disables; V4 is already level natively)")
    p.add_argument("--no-hook-wrist", action="store_true", help="Disable automatic wrist-flex hook leveling during tabletop descent")
    p.add_argument("--grasp-radial-trim-cm", type=float, default=0.0, help="Radial grasp trim in cm near table (0 for V4; V3 used -0.8)")
    p.add_argument("--min-place-z-cm", type=float, default=18.4, help="Minimum jaw height (cm) over side box so deep box rim is cleared while wrist_flex stays <= 88°")
    p.add_argument("--no-clamp-left-roll", action="store_true", help="Disable +/-35 deg wrist_roll clamp over side box")
    p.add_argument("--clamp-side-roll", action="store_true", help="Enable +/-35 deg wrist_roll clamp over -Y box (off by default to avoid +/-35 deg snap)")
    p.add_argument("--real-grip-min-deg", type=float, default=-56.0, help="Lower clamp on real gripper angle (deg, e.g. -54..-58 grips firmly without hitting hard limit)")
    p.add_argument("--no-auto-stop", action="store_true", help="Disable early stop after placing snack in box")
    p.add_argument("--max-temp-c", type=float, default=62.0, help="Auto-pause and relax torque if confirmed motor temp reaches this (C)")
    p.add_argument("--residual-ckpt", default="", help="Optional trained Residual SAC checkpoint (.pt) to apply 30Hz fine correction")
    p.add_argument("--dry-run", action="store_true", help="Run full async MLX loop with synthetic frames (no hardware)")
    return p.parse_args()


def compute_neutral_home_deg() -> np.ndarray:
    return np.concatenate([NEUTRAL_HOME_JOINTS_DEG, [float(NEUTRAL_HOME_GRIP_DEG)]])


def main():
    args = parse_args()

    if args.relax or args.status:
        arm = RealArm(port=args.port, calibration=args.calib, enable_torque=False)
        try:
            if args.status:
                arm.print_status()
            else:
                arm.disable_torque()
                print("Servo torque disabled.")
        finally:
            arm.close()
        return

    print(f"Loading MLX bundle from {args.mlx_dir} ...")
    engine = AsyncMLXInferenceEngine(
        args.mlx_dir,
        chunk_exec_steps=args.chunk_steps,
        deterministic=(not args.stochastic),
        hook_tilt=(1.0 if args.no_hook_wrist else args.hook_tilt),
        grasp_radial_trim_m=(args.grasp_radial_trim_cm / 100.0),
        min_place_z_m=(args.min_place_z_cm / 100.0),
        blend_steps=args.blend_steps,
        clamp_left_roll=(args.clamp_side_roll and not args.no_clamp_left_roll),
    )
    engine.warmup(args.task)
    if args.residual_ckpt:
        engine.load_residual_actor(args.residual_ckpt)
    print(f"MLX warmup complete | task={args.task!r}")

    kin_guard = SO101Kinematics()
    home_q6_deg = compute_neutral_home_deg()
    arm = None if args.dry_run else RealArm(port=args.port, calibration=args.calib, enable_torque=True)
    cam_env = None if args.dry_run else DualCameraCapture(args.env_cam)
    cam_wrist = None if args.dry_run else DualCameraCapture(args.wrist_cam, rotate=args.wrist_rotate, flip=args.wrist_flip)

    trial_records = []
    try:
        for trial in range(1, args.num_trials + 1):
            if arm is not None:
                try:
                    temps = arm.read_temps_c()
                    hottest = max(temps)
                    if hottest >= args.max_temp_c:
                        print(f"[Thermal Guard] Motor temp {hottest}°C >= {args.max_temp_c:.0f}°C ({list(temps)}). Relaxing torque to cool down...")
                        arm.disable_torque()
                        while hottest >= args.max_temp_c - 6.0:
                            time.sleep(5.0)
                            temps = arm.read_temps_c()
                            hottest = max(temps)
                            print(f"  cooling... max={hottest}°C {list(temps)}")
                        arm.enable_torque()
                        print(f"[Thermal Guard] Cooled to {hottest}°C, torque re-enabled.")
                except Exception as exc:
                    print(f"[Thermal Guard] Pre-trial check warning: {exc}")

            if args.num_trials > 1 and not args.dry_run:
                input(f"\n[Trial {trial}/{args.num_trials}] Place object & box ANYWHERE on table, then press ENTER...")

            if arm is not None and (args.auto_home or args.auto_pregrasp):
                print(f"Moving to neutral object-agnostic ready pose: {np.round(home_q6_deg, 1).tolist()} deg ...")
                arm.move_to(home_q6_deg, duration=2.0)
                time.sleep(0.2)

            engine.clear()
            last_cmd_deg = home_q6_deg[:5].copy()
            last_grip_deg = float(home_q6_deg[5])
            if arm is not None:
                j_init, g_init = arm.read_state()
                last_cmd_deg = j_init.copy()
                last_grip_deg = float(g_init)

            step = 0
            tick_dts = []
            comm_err_streak = 0
            hot_streak = 0
            carried_high_closed_steps = 0
            placed_done = False
            post_place_steps = 0
            grip_hist: deque[float] = deque(maxlen=12)
            while step < args.max_steps:
                t0 = time.perf_counter()

                if arm is not None:
                    try:
                        st = arm.read_full_state()
                        rj = np.array(st.q_deg[:5], dtype=np.float64)
                        rg = float(st.q_deg[5])
                        motor_temps = st.temperature_c
                        motor_currents = st.current
                        comm_err_streak = 0
                        # Confirm high temp across consecutive reads so a 1-byte serial glitch (e.g. 122/150°C) never aborts a trial
                        if st.max_temperature_c >= args.max_temp_c + 4.0:
                            confirmed_temps = arm.read_temps_c()
                            if max(confirmed_temps) >= args.max_temp_c + 4.0:
                                hot_streak += 1
                            else:
                                hot_streak = 0
                                motor_temps = confirmed_temps
                            if hot_streak >= 2:
                                print(f"\n[Thermal Guard] Confirmed motor hit {max(confirmed_temps)}°C (temps={list(confirmed_temps)}). Relaxing torque safely!")
                                arm.disable_torque()
                                break
                        else:
                            hot_streak = 0
                    except Exception as exc:
                        comm_err_streak += 1
                        cause = getattr(exc, "__cause__", None)
                        status_val = getattr(exc, "status", None) or getattr(cause, "status", None)
                        print(f"\n[Bus Warning] read_state error #{comm_err_streak}: {exc} (status={status_val}, cause={cause!r})")
                        if comm_err_streak >= 4:
                            print("[Bus Guard] Persistent servo communication error; stopping trial safely.")
                            break
                        time.sleep(0.03)
                        continue
                    state_rad = real_to_sim_state(rj, rg)
                    img_f = cam_env.read_rgb()
                    img_w = cam_wrist.read_rgb()
                else:
                    rj = home_q6_deg[:5].copy()
                    rg = float(home_q6_deg[5])
                    motor_temps = (35, 35, 35, 35, 35, 35)
                    motor_currents = (0, 0, 0, 0, 0, 0)
                    state_rad = real_to_sim_state(rj, rg)
                    img_f = np.full((IMG_H, IMG_W, 3), 210, dtype=np.uint8)
                    img_w = np.full((IMG_H, IMG_W, 3), 180, dtype=np.uint8)

                if args.save_frames and trial == 1 and step < 3:
                    from PIL import Image

                    sf = Path(args.save_frames)
                    sf.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img_f).save(sf / f"real_env_{step}.png")
                    Image.fromarray(img_w).save(sf / f"real_wrist_{step}.png")

                if engine.buffer_len() <= args.buffer_low and not engine.has_pending_or_ready():
                    engine.submit_obs_if_idle(img_f, img_w, state_rad, args.task, step_idx=step)

                act_rad = engine.pop_action(current_step_idx=step)
                if act_rad is None:
                    # Wait briefly on very first chunk of episode
                    time.sleep(0.01)
                    continue
                act_rad = engine.apply_residual_step(img_f, img_w, state_rad, act_rad)

                tgt_deg, tgt_grip_deg = sim_to_real_action(act_rad)
                tgt_grip_deg = float(max(tgt_grip_deg, args.real_grip_min_deg))

                # Auto-stop cleanly after carrying snack over side box (|y| >= 15.5 cm) and releasing it (saves heat & time)
                mid_now, _, _, _ = kin_guard.jaw_midpoint_and_axes(state_rad[:5], float(np.rad2deg(state_rad[5])))
                if mid_now[2] >= 0.10 and tgt_grip_deg < -35.0:
                    carried_high_closed_steps += 1
                if not placed_done and carried_high_closed_steps >= 12 and abs(mid_now[1]) >= 0.155 and mid_now[2] >= 0.12 and tgt_grip_deg > -10.0:
                    placed_done = True
                    post_place_steps = 0

                if placed_done:
                    post_place_steps += 1
                    if not args.no_auto_stop and post_place_steps >= 24:
                        print(f"\n  [Auto Stop] Released over box at step={step}, finishing trial cleanly.")
                        break

                # Keep wrist_flex out of 95-100 deg mechanical hard stop so Motor 4 does not overheat
                tgt_deg[3] = float(np.clip(tgt_deg[3], -92.0, 88.0))
                delta = np.clip(tgt_deg - last_cmd_deg, -args.max_step_deg, args.max_step_deg)
                stepped_deg = last_cmd_deg + delta
                cmd_deg = args.ema_alpha * last_cmd_deg + (1.0 - args.ema_alpha) * stepped_deg
                last_cmd_deg = cmd_deg.copy()

                if arm is not None:
                    try:
                        # Track gripper travel once closed past -40 deg: snap closed with full requested force,
                        # then once settled against the snack/stop (<= 1.2 deg movement over 12 ticks or current >= 160),
                        # cap stall pinch error at rg - 2.5 deg so Motor 6 holds firmly without tripping 1.3s STS3215 overload!
                        grip_hist.append(rg)
                        grip_settled = len(grip_hist) == grip_hist.maxlen and (max(grip_hist) - min(grip_hist)) <= 1.2
                        grip_high_curr = motor_currents[5] >= 160
                        if tgt_grip_deg < -40.0 and rg <= -40.0 and (grip_settled or grip_high_curr):
                            cmd_grip_deg = float(max(tgt_grip_deg, rg - 2.5))
                        elif motor_temps[5] >= args.max_temp_c - 6.0 and tgt_grip_deg < -25.0 and rg > tgt_grip_deg + 14.0:
                            cmd_grip_deg = float(max(tgt_grip_deg, rg - 12.0))
                        else:
                            cmd_grip_deg = tgt_grip_deg
                        arm.send_target(cmd_deg, cmd_grip_deg)
                        last_grip_deg = cmd_grip_deg
                    except Exception as exc:
                        print(f"\n[Safety/Bus Guard] send_target stopped trial safely: {exc}")
                        break

                dt = time.perf_counter() - t0
                tick_dts.append(dt * 1000.0)
                if step % 30 == 0:
                    print(
                        f"  step={step:3d} buf={engine.buffer_len():2d} "
                        f"chunk_ms={engine.last_chunk_ms:.0f}ms loop_dt={dt*1000:.1f}ms "
                        f"cmd_deg={np.round(cmd_deg, 1).tolist()} grip={last_grip_deg:.1f} rg={rg:.1f}"
                    )
                step += 1
                sleep_s = (1.0 / args.fps) - dt
                if sleep_s > 0:
                    time.sleep(sleep_s)

            print(
                f"Trial {trial} finished: steps={step}, mean_loop={np.mean(tick_dts):.2f}ms, "
                f"p95_loop={np.percentile(tick_dts, 95):.2f}ms, chunk_infer={engine.last_chunk_ms:.1f}ms"
            )

            if args.num_trials > 1 and not args.dry_run:
                ans = input("Did the snack land inside the box? [y/n]: ").strip().lower()
                ok = ans.startswith("y")
                trial_records.append({"trial": trial, "task": args.task, "success": int(ok)})

        if trial_records:
            csv_p = Path(args.csv_out)
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            with csv_p.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["trial", "task", "success"])
                w.writeheader()
                w.writerows(trial_records)
            rate = 100.0 * sum(r["success"] for r in trial_records) / len(trial_records)
            print(f"\n=== Real-Robot Evaluation: {sum(r['success'] for r in trial_records)}/{len(trial_records)} ({rate:.1f}%) ===")
            print(f"Saved CSV: {csv_p}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        engine.shutdown()
        if cam_env is not None:
            cam_env.close()
        if cam_wrist is not None:
            cam_wrist.close()
        if arm is not None:
            arm.close()


if __name__ == "__main__":
    main()

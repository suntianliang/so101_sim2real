#!/usr/bin/env python3
"""
Render Nominal Simulated Front & Wrist Camera Views at Pre-Grasp for Sim-to-Real Verification.

Outputs `calib/sim_env_ref.png`, `calib/sim_wrist_ref.png`, and (if real reference frames exist in
`calib/real_env_ref.png` & `calib/real_wrist_ref.png`) a side-by-side comparison grid
`calib/sim_vs_real_grid.png`.

Usage:
    python check_sim2real_views.py
"""
from __future__ import annotations

import os
import sys

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl" if sys.platform.startswith("linux") else "cgl"

from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

from so101_adapter import DEFAULT_XML_PATH, PROJECT_DIR, sim_to_real_action
from goto_pregrasp import SO101Kinematics
from collect_sim_lerobot import IMAGE_H, IMAGE_W


def main():
    calib_dir = PROJECT_DIR / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    kin = SO101Kinematics(DEFAULT_XML_PATH)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)

    # Nominal measured tabletop setup:
    #   Snack at x=0.155m, y=0.0m, z=0.012m (horizontal along Y)
    #   Box at x=0.155m, y=+0.135m (13.5cm right in front camera view)
    #   Arm at pre_grasp: 5cm above snack, pointing vertically down, jaws open (~6cm gap)
    grip_deg = kin.grip_deg_for_gap(0.060)
    q5_rad, pos_err = kin.solve_ik([0.155, 0.0, 0.062], pinch_yaw_rad=0.0, max_tilt_deg=5.0, grip_deg=grip_deg)

    mujoco.mj_resetData(model, data)
    data.qpos[:5] = q5_rad
    data.qpos[5] = np.deg2rad(grip_deg)
    data.ctrl[:5] = q5_rad
    data.ctrl[5] = np.deg2rad(grip_deg)

    snack_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "snack_bar_joint")]
    box_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_box_joint")]
    data.qpos[snack_qadr : snack_qadr + 3] = [0.155, 0.0, 0.012]
    data.qpos[snack_qadr + 3 : snack_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[box_qadr : box_qadr + 3] = [0.155, 0.135, 0.065]
    data.qpos[box_qadr + 3 : box_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=IMAGE_H, width=IMAGE_W)
    fc_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    wc_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")

    renderer.update_scene(data, camera=fc_id)
    sim_env = Image.fromarray(renderer.render())
    sim_env_path = calib_dir / "sim_env_ref.png"
    sim_env.save(sim_env_path)

    renderer.update_scene(data, camera=wc_id)
    sim_wrist = Image.fromarray(renderer.render())
    sim_wrist_path = calib_dir / "sim_wrist_ref.png"
    sim_wrist.save(sim_wrist_path)

    real_j, real_g = sim_to_real_action(np.concatenate([q5_rad, [np.deg2rad(grip_deg)]]))
    print(f"Saved: {sim_env_path}")
    print(f"Saved: {sim_wrist_path}")
    print(f"IK pos_err={pos_err*1000:.2f} mm | Real pre_grasp deg={np.round(real_j, 1).tolist()}, grip={real_g:.1f} deg")

    real_env_path = calib_dir / "real_env_ref.png"
    real_wrist_path = calib_dir / "real_wrist_ref.png"
    if real_env_path.exists() and real_wrist_path.exists():
        re_img = Image.open(real_env_path).convert("RGB").resize((IMAGE_W, IMAGE_H))
        rw_img = Image.open(real_wrist_path).convert("RGB").resize((IMAGE_W, IMAGE_H))
        grid = Image.new("RGB", (IMAGE_W * 2, IMAGE_H * 2))
        grid.paste(re_img, (0, 0))
        grid.paste(sim_env, (IMAGE_W, 0))
        grid.paste(rw_img, (0, IMAGE_H))
        grid.paste(sim_wrist, (IMAGE_W, IMAGE_H))
        grid_path = calib_dir / "sim_vs_real_grid.png"
        grid.save(grid_path)
        print(f"Saved side-by-side comparison (Left=Real, Right=Sim): {grid_path}")


if __name__ == "__main__":
    main()

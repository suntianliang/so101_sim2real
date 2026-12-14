#!/usr/bin/env python3
"""
SO-101 Official MJCF Dual-Jaw Midpoint IK & Pre-Grasp Positioning Tool.

Solves 5-DoF IK directly on `so101_scene.xml` for the midpoint between `fixed_jaw` tip
and `moving_jaw` tip at a specified jaw aperture, accounting for the asymmetric lateral
shift of SO-101's single-moving-jaw gripper.

Also serves as a CLI tool on Mac mini 4 to move the real SO-101 arm smoothly to the exact
`pre_grasp` pose (5 cm above the snack, gripper pointing vertically down, jaws open).

Usage:
    # Print computed pre_grasp angles (sim rad + real deg) without moving hardware:
    python goto_pregrasp.py --dry-run

    # Move real arm to pre_grasp above snack at x=0.155m, y=0.0m:
    python goto_pregrasp.py --obj-x 0.155 --obj-y 0.0 --obj-z 0.012 --approach 0.05
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import minimize

from so101_adapter import (
    DEFAULT_XML_PATH,
    DEFAULT_SERIAL_PORT,
    DEFAULT_CALIB_PATH,
    NEUTRAL_HOME_JOINTS_DEG,
    NEUTRAL_HOME_GRIP_DEG,
    RealArm,
    sim_to_real_action,
)


class SO101Kinematics:
    """Kinematics & IK helper bound to the official `so101_scene.xml` model."""

    def __init__(self, xml_path: str | Path = DEFAULT_XML_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.fixed_tip_gid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1"
        )
        self.moving_tip_gid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip1"
        )
        self.gripper_bid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
        )
        self.bounds = [tuple(self.model.jnt_range[i]) for i in range(5)]

    def jaw_midpoint_and_axes(
        self, q5_rad: np.ndarray, grip_deg: float = 20.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (jaw_midpoint_xyz, finger_dir_unit, pinch_vec_unit_xy, tip_gap_m)."""
        self.data.qpos[:5] = q5_rad
        self.data.qpos[5] = np.deg2rad(grip_deg)
        mujoco.mj_kinematics(self.model, self.data)
        p_fix = self.data.geom_xpos[self.fixed_tip_gid].copy()
        p_mov = self.data.geom_xpos[self.moving_tip_gid].copy()
        mid = 0.5 * (p_fix + p_mov)

        fdir = p_fix - self.data.xpos[self.gripper_bid]
        fdir = fdir / (np.linalg.norm(fdir) + 1e-9)

        pvec = p_mov - p_fix
        gap = float(np.linalg.norm(pvec))
        pvec_xy = np.array([pvec[0], pvec[1], 0.0], dtype=np.float64)
        pvec_xy = pvec_xy / (np.linalg.norm(pvec_xy) + 1e-9)
        return mid, fdir, pvec_xy, gap

    def grip_deg_for_gap(self, target_gap_m: float, q5_rad: np.ndarray | None = None) -> float:
        """Find sim gripper angle (deg in [-10, 70]) that yields `target_gap_m` between jaw tips."""
        q5 = np.deg2rad([0.0, -45.0, 45.0, 85.0, 0.0]) if q5_rad is None else q5_rad
        best_deg = 25.0
        best_err = 1e9
        for deg in np.linspace(-8.0, 68.0, 77):
            _, _, _, gap = self.jaw_midpoint_and_axes(q5, float(deg))
            err = abs(gap - target_gap_m)
            if err < best_err:
                best_err = err
                best_deg = float(deg)
        return best_deg

    def solve_ik(
        self,
        target_xyz: np.ndarray | list[float],
        pinch_yaw_rad: float = 0.0,
        max_tilt_deg: float = 5.0,
        grip_deg: float = 22.0,
        q_seed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve 5-DoF joint angles (radians) placing the open jaw midpoint at `target_xyz`.

        Args:
            target_xyz: Target Cartesian midpoint [x, y, z] in meters (table surface z = 0).
            pinch_yaw_rad: Desired jaw closing axis angle in XY plane (0 = pinch along X,
                straddling an object whose long axis lies along Y / horizontal in front camera).
            max_tilt_deg: Maximum allowed angle of fingers from straight down (-Z).
                Use ~5 deg for vertical tabletop grasps and 30-45 deg for high box clearance.
            grip_deg: Sim gripper opening angle (deg) used to compute exact midpoint offset.
            q_seed: 5-D seed joint vector in radians.

        Returns:
            (q5_rad, pos_err_m)
        """
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        pan_guess = float(np.arctan2(-tgt[1], max(tgt[0], 0.05)))
        if q_seed is None:
            seed = np.array([pan_guess, -0.80, 0.78, 1.48, 0.0], dtype=np.float64)
        else:
            seed = np.asarray(q_seed, dtype=np.float64).copy()

        cos_t = float(np.cos(np.deg2rad(max_tilt_deg)))
        pinch_des = np.array([np.cos(pinch_yaw_rad), np.sin(pinch_yaw_rad), 0.0], dtype=np.float64)

        def loss(q5: np.ndarray) -> float:
            mid, fdir, pvec_xy, _ = self.jaw_midpoint_and_axes(q5, grip_deg)
            pos_err = float(np.sum((mid - tgt) ** 2))
            # Finger direction z-component must be <= -cos_t (within max_tilt_deg of downward)
            tilt_pen = max(0.0, float(fdir[2]) - (-cos_t)) ** 2
            # Align jaw pinch direction parallel (or anti-parallel) to pinch_des
            yaw_pen = 1.0 - float(np.dot(pvec_xy, pinch_des)) ** 2
            reg = 2e-4 * float(np.sum((q5 - seed) ** 2))
            return 250.0 * pos_err + 12.0 * tilt_pen + 1.5 * yaw_pen + reg

        res = minimize(loss, seed, method="L-BFGS-B", bounds=self.bounds)
        mid, _, _, _ = self.jaw_midpoint_and_axes(res.x, grip_deg)
        pos_err_m = float(np.linalg.norm(mid - tgt))
        return res.x.astype(np.float64), pos_err_m


def parse_args():
    p = argparse.ArgumentParser(description="Move SO-101 to neutral object-agnostic home pose (or optional IK pose)")
    p.add_argument("--home", action="store_true", default=True, help="Move to object-agnostic neutral ready pose (default)")
    p.add_argument("--ik", action="store_true", help="Move to an explicit (obj-x, obj-y) IK pose instead of neutral home")
    p.add_argument("--obj-x", type=float, default=0.200, help="Object X distance in front of base origin (m)")
    p.add_argument("--obj-y", type=float, default=0.000, help="Object lateral Y offset (m, +Y is right in front cam)")
    p.add_argument("--obj-z", type=float, default=0.012, help="Object center height above table z=0 (m)")
    p.add_argument("--obj-yaw-deg", type=float, default=90.0,
                   help="Object long-axis yaw in XY (90 deg = horizontal in front cam -> pinch along X)")
    p.add_argument("--approach", type=float, default=0.050, help="Hover height above object center (m)")
    p.add_argument("--grip-gap", type=float, default=0.060, help="Initial open finger gap (m)")
    p.add_argument("--port", default=DEFAULT_SERIAL_PORT)
    p.add_argument("--calib", default=str(DEFAULT_CALIB_PATH))
    p.add_argument("--duration", type=float, default=2.5)
    p.add_argument("--dry-run", action="store_true", help="Print target angles only without connecting to arm")
    return p.parse_args()


def main():
    args = parse_args()
    kin = SO101Kinematics()
    if not args.ik:
        real_joints_deg = NEUTRAL_HOME_JOINTS_DEG.copy()
        real_grip_deg = float(NEUTRAL_HOME_GRIP_DEG)
        q5_rad = np.deg2rad(real_joints_deg)
        mid, fdir, _, gap = kin.jaw_midpoint_and_axes(q5_rad, 15.8)
        print("Mode                     : Object-Agnostic Neutral Ready Pose (no fixed object position needed)")
        print(f"Jaw midpoint in sim (m)  : {np.round(mid, 4).tolist()}  (gap={gap*100:.1f} cm)")
        print(f"Finger pointing vector   : {np.round(fdir, 3).tolist()}")
        print(f"Real arm joints (deg)    : {np.round(real_joints_deg, 2).tolist()}")
        print(f"Real gripper (deg)       : {real_grip_deg:.1f}")
    else:
        target = np.array([args.obj_x, args.obj_y, args.obj_z + args.approach], dtype=np.float64)
        pinch_yaw = np.deg2rad(args.obj_yaw_deg - 90.0)
        grip_deg = kin.grip_deg_for_gap(args.grip_gap)
        q5_rad, pos_err = kin.solve_ik(target, pinch_yaw_rad=pinch_yaw, max_tilt_deg=15.0, grip_deg=grip_deg)
        sim_action = np.concatenate([q5_rad, [np.deg2rad(grip_deg)]])
        real_joints_deg, real_grip_deg = sim_to_real_action(sim_action)
        mid, fdir, _, gap = kin.jaw_midpoint_and_axes(q5_rad, grip_deg)
        print(f"Target pre_grasp xyz (m) : {np.round(target, 4).tolist()}")
        print(f"Achieved jaw midpoint (m): {np.round(mid, 4).tolist()}  (pos_err={pos_err*1000:.2f} mm)")
        print(f"Finger pointing vector   : {np.round(fdir, 3).tolist()}  (gap={gap*100:.1f} cm)")
        print(f"Real arm joints (deg)    : {np.round(real_joints_deg, 2).tolist()}")
        print(f"Real gripper (deg)       : {real_grip_deg:.1f}")

    if args.dry_run:
        return

    arm = RealArm(port=args.port, calibration=args.calib, enable_torque=True)
    try:
        print(f"Moving real arm over {args.duration:.1f}s ...")
        arm.move_to(np.concatenate([real_joints_deg, [real_grip_deg]]), duration=args.duration)
        arm.print_status()
    finally:
        arm.close()


if __name__ == "__main__":
    main()

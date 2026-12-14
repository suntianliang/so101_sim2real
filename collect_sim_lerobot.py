#!/usr/bin/env python3
"""
SO-101 Domain-Randomized MuJoCo Trajectory Collector -> LeRobot v3 Dataset.

Streams expert pick-and-place episodes directly into LeRobot v3 format (H.264 MP4 dual cameras
+ 6-D radian state/action) without intermediate uncompressed HDF5 files.

Features:
  1. Official SO-101 CAD mesh & single-moving-jaw physics (`so101_scene.xml`).
  2. Dual cameras (`observation.images.front` + `observation.images.wrist` at 640x360 16:9, 30 FPS).
  3. Primary task (`--mode snack` or default 75% in `--mode mixed`):
        Chocolate-bar snack pick-and-place into ~14 cm open box with fixed instruction:
       "pick up the snack and place it in the box"
  4. Multi-object language-conditioned mode (`--mode multi` or 25% in `--mode mixed`):
       Randomizes target shape (`snack`, `block`, `cylinder`, `roll`) + color + optional distractor
       object on the table with explicit language instructions (e.g.
       "pick up the red cylinder and place it in the box") so the VLA learns genuine language-to-object
       grounding for future objects instead of blindly grasping any object on the table.
  5. Large-scale domain randomization:
       - Object position, yaw, dimensions, mass, friction, and wrapper/surface color
       - Box position, yaw, and cardboard/wall colors
       - Tabletop tint, background floor tint, directional lighting pose/intensity
       - Environment & wrist camera extrinsics micro-jitter (position + orientation)
       - Pre-grasp joint start perturbation (so the policy recovers from real positioning tolerances)

Usage:
    # Quick diagnostic dry-run (no dataset written):
    python collect_sim_lerobot.py --n 10 --dry-run --mode mixed

    # Collect 1000 pure snack episodes (fast baseline):
    python collect_sim_lerobot.py --n 1000 --mode snack --root data/lerobot_so101_snack

    # Collect 2000 mixed episodes (75% primary snack + 25% multi-object language-grounded):
    python collect_sim_lerobot.py --n 2000 --mode mixed --root data/lerobot_so101_mixed
"""
from __future__ import annotations

import os
import sys
import argparse
from collections import Counter
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl" if sys.platform.startswith("linux") else "cgl"

import numpy as np
import mujoco

from so101_adapter import (
    DEFAULT_XML_PATH,
    JOINT_NAMES_6,
    NEUTRAL_HOME_SIM_RAD,
    PRIMARY_TASK,
    SIM_GRIP_CLOSE_DEG,
)
from goto_pregrasp import SO101Kinematics

FPS = 30
IMAGE_H, IMAGE_W = 360, 640  # 16:9 aspect ratio matching 1080p cameras
IMAGE_KEY_FRONT = "observation.images.front"
IMAGE_KEY_WRIST = "observation.images.wrist"

CANDIDATE_BODIES = {
    "snack": ("snack_bar", "snack_bar_joint", "snack_bar_geom"),
    "cylinder": ("cylinder_puck", "cylinder_puck_joint", "cylinder_puck_geom"),
    "roll": ("horizontal_roll", "horizontal_roll_joint", "horizontal_roll_geom"),
}

SNACK_COLORS = [
    ("brown", (0.30, 0.15, 0.08)),
    ("dark brown", (0.22, 0.11, 0.06)),
    ("chocolate", (0.38, 0.19, 0.09)),
    ("tan", (0.48, 0.28, 0.14)),
    ("red", (0.68, 0.16, 0.12)),
]

MULTI_COLORS = [
    ("brown", (0.30, 0.15, 0.08)),
    ("red", (0.82, 0.18, 0.18)),
    ("green", (0.18, 0.70, 0.24)),
    ("blue", (0.18, 0.32, 0.84)),
    ("yellow", (0.88, 0.76, 0.14)),
    ("orange", (0.90, 0.46, 0.12)),
    ("purple", (0.58, 0.26, 0.78)),
]


def quat_from_yaw(yaw_rad: float) -> list[float]:
    return [float(np.cos(yaw_rad * 0.5)), 0.0, 0.0, float(np.sin(yaw_rad * 0.5))]


def build_scene_ids(model: mujoco.MjModel) -> dict:
    def jid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)

    def bid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)

    def gid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)

    def tid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, n)

    ctx = {
        "front_cam": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front"),
        "wrist_cam": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"),
        "table_geom": gid("table_geom"),
        "floor_geom": gid("floor_geom"),
        "box_body": bid("target_box"),
        "box_qadr": model.jnt_qposadr[jid("target_box_joint")],
        "box_bottom": gid("box_bottom"),
        "box_walls": [
            gid("box_wall_pos_y"),
            gid("box_wall_neg_y"),
            gid("box_wall_pos_x"),
            gid("box_wall_neg_x"),
        ],
        "distractor_body": bid("distractor_obj"),
        "distractor_qadr": model.jnt_qposadr[jid("distractor_obj_joint")],
        "distractor_geom": gid("distractor_obj_geom"),
        "clutter_qadr": model.jnt_qposadr[jid("clutter_stand_joint")],
        "clutter_geoms": [gid("clutter_stand_geom"), gid("clutter_cable1"), gid("clutter_cable2")],
        "fixed_tip": gid("fixed_jaw_sph_tip1"),
        "moving_tip": gid("moving_jaw_sph_tip1"),
        "tex_ids": {
            "table": tid("table_tex"),
            "floor": tid("floor_tex"),
            "snack": tid("snack_tex"),
            "box": tid("box_wall_tex"),
        },
        "candidates": {},
        "nominal_cam_pos": model.cam_pos.copy(),
        "nominal_cam_quat": model.cam_quat.copy(),
        "nominal_cam_fovy": model.cam_fovy.copy(),
        "nominal_light_pos": model.light_pos.copy(),
        "nominal_light_dir": model.light_dir.copy(),
    }
    for kind, (bname, jname, gname) in CANDIDATE_BODIES.items():
        ctx["candidates"][kind] = {
            "body": bid(bname),
            "qadr": model.jnt_qposadr[jid(jname)],
            "geom": gid(gname),
        }
    return ctx


def sync_renderer_model(
    src_model: mujoco.MjModel,
    dst_model: mujoco.MjModel,
    renderer: mujoco.Renderer | None = None,
) -> None:
    """Copy per-episode domain-randomized visual/geometric fields & textures onto the renderer MjModel."""
    dst_model.cam_pos[:] = src_model.cam_pos
    dst_model.cam_quat[:] = src_model.cam_quat
    dst_model.cam_fovy[:] = src_model.cam_fovy
    dst_model.light_pos[:] = src_model.light_pos
    dst_model.light_dir[:] = src_model.light_dir
    dst_model.light_diffuse[:] = src_model.light_diffuse
    dst_model.light_ambient[:] = src_model.light_ambient
    dst_model.light_castshadow[:] = src_model.light_castshadow
    dst_model.geom_rgba[:] = src_model.geom_rgba
    dst_model.geom_size[:] = src_model.geom_size
    dst_model.geom_rbound[:] = src_model.geom_rbound
    dst_model.tex_data[:] = src_model.tex_data
    if renderer is not None:
        for tid in range(dst_model.ntex):
            mujoco.mjr_uploadTexture(dst_model, renderer._mjr_context, tid)


def park_all_objects(model: mujoco.MjModel, data: mujoco.MjData, ctx: dict) -> None:
    for idx, spec in enumerate(ctx["candidates"].values()):
        g = spec["geom"]
        qa = spec["qadr"]
        model.geom_contype[g] = 0
        model.geom_conaffinity[g] = 0
        data.qpos[qa : qa + 3] = [-0.3 - 0.1 * idx, 0.0, -2.0]
        data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
    dg = ctx["distractor_geom"]
    da = ctx["distractor_qadr"]
    model.geom_contype[dg] = 0
    model.geom_conaffinity[dg] = 0
    data.qpos[da : da + 3] = [-0.6, 0.0, -2.0]
    data.qpos[da + 3 : da + 7] = [1.0, 0.0, 0.0, 0.0]
    cq = ctx["clutter_qadr"]
    data.qpos[cq : cq + 3] = [-0.8, 0.0, -2.0]
    data.qpos[cq + 3 : cq + 7] = [1.0, 0.0, 0.0, 0.0]


def _write_tex(model: mujoco.MjModel, tid: int, img_rgb: np.ndarray) -> None:
    if tid < 0:
        return
    adr = model.tex_adr[tid]
    h, w, ch = model.tex_height[tid], model.tex_width[tid], model.tex_nchannel[tid]
    if img_rgb.shape != (h, w, ch):
        raise ValueError(f"Texture {tid} expected {(h, w, ch)}, got {img_rgb.shape}")
    model.tex_data[adr : adr + h * w * ch] = img_rgb.ravel()


def randomize_procedural_textures(
    model: mujoco.MjModel, ctx: dict, spec: dict, rng: np.random.RandomState
) -> None:
    """Generate realistic domain-randomized textures for table, snack wrapper, cardboard box & floor."""
    # 1. Table texture: realistic off-white / light-gray surface [135..225] with subtle seams, gradient, scuffs & optional tape
    base_v = float(rng.uniform(148.0, 222.0))
    tint = rng.uniform(-8.0, 8.0, size=3)
    tbl = np.zeros((512, 512, 3), dtype=np.float32)
    tbl[:, :, :] = base_v + tint
    gx = np.linspace(float(rng.uniform(-14, 4)), float(rng.uniform(-4, 14)), 512)[:, None, None]
    gy = np.linspace(float(rng.uniform(-12, 6)), float(rng.uniform(-6, 12)), 512)[None, :, None]
    tbl += gx + gy + rng.normal(0.0, float(rng.uniform(1.0, 3.2)), (512, 512, 3))
    # Random faint panel seam lines (matching subtle modular folding table seams)
    if rng.uniform() < 0.70:
        r_seam = int(rng.randint(240, 420))
        tbl[r_seam : r_seam + 2, :, :] -= float(rng.uniform(7.0, 15.0))
    if rng.uniform() < 0.70:
        c_seam = int(rng.randint(310, 450))
        tbl[:, c_seam : c_seam + 2, :] -= float(rng.uniform(7.0, 15.0))
    # Subtle radial vignetting
    yy, xx = np.mgrid[0:512, 0:512]
    dist2 = ((yy - 256.0) / 256.0) ** 2 + ((xx - 256.0) / 256.0) ** 2
    tbl -= dist2[:, :, None] * float(rng.uniform(4.0, 18.0))
    _write_tex(model, ctx["tex_ids"]["table"], np.clip(tbl, 20, 250).astype(np.uint8))

    # 2. Snack wrapper texture: rich wrapper base + glossy highlights + bright printed logo/graphic patches + crimped ends
    base_rgb = np.clip(np.array(spec["rgb"]) * 255.0, 25, 235)
    snk = np.zeros((128, 256, 3), dtype=np.float32)
    snk[:, :, :] = base_rgb
    snk += rng.normal(0.0, 6.0, (128, 256, 3))
    # Printed label / logo bands (red/yellow/cream/white graphics like retail chocolate/wafer wrappers)
    if rng.uniform() < 0.90:
        logo_x = int(rng.randint(18, 55))
        palette = [[195, 45, 35], [220, 60, 40], [230, 185, 45], [215, 210, 200]]
        snk[24:104, logo_x : logo_x + int(rng.randint(45, 70))] = palette[int(rng.randint(len(palette)))]
        inner_x = logo_x + int(rng.randint(10, 20))
        snk[38:90, inner_x : inner_x + int(rng.randint(25, 42))] = [235, 200, 55]
        art_x = int(rng.randint(135, 175))
        snk[22:106, art_x : art_x + int(rng.randint(45, 75))] = [175, 125, 78]
        # White/silver side seam & crimped foil ends
        seam_y = int(rng.randint(48, 62))
        snk[seam_y : seam_y + int(rng.randint(12, 22)), 14:242] = [212, 208, 204]
        end_col = float(rng.uniform(170, 225))
        snk[:, :14] = end_col
        snk[:, -14:] = end_col
    # Glossy highlight streak along wrapper
    if rng.uniform() < 0.75:
        hy = int(rng.randint(18, 95))
        snk[hy : hy + int(rng.randint(6, 16)), 16:240] += float(rng.uniform(25, 65))
    _write_tex(model, ctx["tex_ids"]["snack"], np.clip(snk, 10, 250).astype(np.uint8))

    # 3. Cardboard box wall texture: retail brown/cardboard + white/red printed labels
    if rng.uniform() < 0.80:
        b_rgb = np.clip([82, 48, 32] + rng.uniform(-22, 35, 3), 25, 190)
    else:
        b_rgb = rng.uniform(55, 180, size=3)
    box = np.zeros((128, 256, 3), dtype=np.float32)
    box[:, :, :] = b_rgb
    box += rng.normal(0.0, 4.0, (128, 256, 3))
    if rng.uniform() < 0.85:
        # White nutrition/info block + red/yellow brand banner
        box[70:116, 18:236] = [205, 204, 198]
        box[76:98, 28:112] = [185, 48, 42]
        box[16:56, 52:198] = [165, 52, 36]
    _write_tex(model, ctx["tex_ids"]["box"], np.clip(box, 10, 245).astype(np.uint8))

    # 4. Floor texture: wood planks + dark room clutter patches (top edge of front camera)
    flr = np.zeros((256, 256, 3), dtype=np.float32)
    flr[:, :, :] = np.clip([95, 70, 46] + rng.uniform(-25, 25, 3), 25, 160)
    for row in range(0, 256, 32):
        flr[row : row + 2, :] -= 20
    if rng.uniform() < 0.75:
        flr[25:125, 15:95] = rng.uniform(20, 65, size=3)  # bin / room clutter
    _write_tex(model, ctx["tex_ids"]["floor"], np.clip(flr, 10, 220).astype(np.uint8))


def sample_episode_spec(rng: np.random.RandomState, mode: str) -> dict:
    if mode == "snack":
        use_multi = False
    elif mode == "multi":
        use_multi = True
    else:
        use_multi = bool(rng.uniform() < 0.25)

    if not use_multi:
        kind = "snack"
        # Chocolate snack bar: ~9.0-14.0 cm long, ~2.4-3.6 cm wide, ~1.2-2.4 cm thick (covers flat Nabati Ahh' wafer & thicker bars)
        half_w = float(rng.uniform(0.012, 0.018))
        half_l = float(rng.uniform(0.045, 0.070))
        half_h = float(rng.uniform(0.006, 0.012))
        geom_size = np.array([half_w, half_l, half_h], dtype=np.float64)
        grasp_w = 2.0 * half_w
        cname, rgb = SNACK_COLORS[rng.randint(len(SNACK_COLORS))]
        rgb_j = np.clip(np.array(rgb) + rng.uniform(-0.04, 0.04, 3), 0.05, 0.95)
        task = PRIMARY_TASK
        use_distractor = False
        distractor = None
    else:
        sub = str(rng.choice(["snack", "block", "cylinder", "roll"]))
        cname, rgb = MULTI_COLORS[rng.randint(len(MULTI_COLORS))]
        rgb_j = np.clip(np.array(rgb) + rng.uniform(-0.04, 0.04, 3), 0.05, 0.95)
        if sub in ("snack", "block"):
            kind = "snack"
            half_w = float(rng.uniform(0.012, 0.018))
            half_l = float(rng.uniform(0.025, 0.055))
            half_h = float(rng.uniform(0.010, 0.016))
            geom_size = np.array([half_w, half_l, half_h], dtype=np.float64)
            grasp_w = 2.0 * half_w
            noun = "snack" if sub == "snack" else f"{cname} block"
        elif sub == "cylinder":
            kind = "cylinder"
            rad = float(rng.uniform(0.016, 0.025))
            half_h = float(rng.uniform(0.014, 0.022))
            geom_size = np.array([rad, half_h, 0.0], dtype=np.float64)
            grasp_w = 2.0 * rad
            noun = f"{cname} cylinder"
        else:
            kind = "roll"
            rad = float(rng.uniform(0.011, 0.015))
            half_l = float(rng.uniform(0.035, 0.048))
            half_h = rad
            geom_size = np.array([rad, half_l, 0.0], dtype=np.float64)
            grasp_w = 2.0 * rad
            noun = f"{cname} roll"

        task = PRIMARY_TASK if noun == "snack" else f"pick up the {noun} and place it in the box"
        use_distractor = bool(noun != "snack" and rng.uniform() < 0.65)
        if use_distractor:
            other_colors = [(c, r) for (c, r) in MULTI_COLORS if c != cname]
            dc, drgb = other_colors[rng.randint(len(other_colors))]
            distractor = {
                "color": dc,
                "rgb": np.array(drgb, dtype=np.float64),
                "size": np.array(
                    [rng.uniform(0.014, 0.020), rng.uniform(0.020, 0.032), rng.uniform(0.012, 0.018)],
                    dtype=np.float64,
                ),
            }
        else:
            distractor = None

    # FULL-TABLE ARBITRARY PLACEMENT (forces genuine visual grounding of both snack and box!):
    #   1) 35% focused near-center tabletop (matches common desktop placement for high precision),
    #      65% full-table uniform across x in [0.145, 0.285] m, y in [-0.135, +0.135] m.
    #   2) Box sampled INDEPENDENTLY across workspace (80% right side +Y, 20% left side -Y)
    #      at least 14.5 cm away from the object so they never overlap.
    focused_center = bool(rng.uniform() < 0.35)
    for _ in range(80):
        if focused_center:
            obj_x = float(rng.uniform(0.155, 0.275))
            obj_y = float(rng.uniform(-0.065, 0.065))
        else:
            obj_x = float(rng.uniform(0.145, 0.285))
            obj_y = float(rng.uniform(-0.135, 0.135))
        if 0.145 <= float(np.hypot(obj_x, obj_y)) <= 0.295:
            break
    obj_z = float(half_h + 0.001)
    # Full 360°/±90° snack orientation diversity (covers both horizontal AND vertical snack placements equally!)
    if focused_center and rng.uniform() < 0.50:
        obj_yaw = float(np.deg2rad(rng.uniform(-25.0, 25.0)))
    else:
        obj_yaw = float(np.deg2rad(rng.uniform(-90.0, 90.0)))

    box_x, box_y = 0.20, 0.18
    for _ in range(120):
        cand_bx = float(rng.uniform(0.145, 0.285))
        # Balanced 50% right (+Y) / 50% left (-Y) box placement, and skip narrow front-occlusion corridor
        # where a tall box sits directly in front of the snack blocking the front camera view.
        if rng.uniform() < 0.50:
            cand_by = float(rng.uniform(0.085, 0.235))
        else:
            cand_by = float(rng.uniform(-0.235, -0.085))
        r_box = float(np.hypot(cand_bx, cand_by))
        sep = float(np.hypot(cand_bx - obj_x, cand_by - obj_y))
        if 0.165 <= r_box <= 0.320 and sep >= 0.145:
            # Skip front-camera occlusion corridor: when box is placed directly between the front camera
            # and the snack (near the line from front_cam ~[0.41, 0.05] through snack), the tall box wall
            # blocks the front camera from seeing the snack at all.
            if cand_bx > obj_x + 0.045 and abs(cand_by - obj_y) < 0.095:
                continue
            box_x, box_y = cand_bx, cand_by
            break
    box_z = 0.065
    box_yaw = float(np.deg2rad(rng.uniform(-35.0, 35.0)))

    return {
        "kind": kind,
        "geom_size": geom_size,
        "half_h": half_h,
        "grasp_w": grasp_w,
        "mass": float(rng.uniform(0.020, 0.065)),
        "rgb": rgb_j,
        "task": task,
        "obj_pos": [obj_x, obj_y, obj_z],
        "obj_yaw": obj_yaw,
        "box_pos": [box_x, box_y, box_z],
        "box_yaw": box_yaw,
        "use_distractor": use_distractor,
        "distractor": distractor,
    }


def apply_domain_randomization(
    model: mujoco.MjModel, data: mujoco.MjData, ctx: dict, spec: dict, rng: np.random.RandomState
) -> None:
    mujoco.mj_resetData(model, data)
    data.qvel[:] = 0.0
    park_all_objects(model, data, ctx)

    # Activate chosen target object
    cand = ctx["candidates"][spec["kind"]]
    og = cand["geom"]
    oa = cand["qadr"]
    model.geom_contype[og] = 1
    model.geom_conaffinity[og] = 1
    if spec["kind"] == "roll":
        # `fromto` cylinder stores radius in size[0]; update vertices via size[0]
        model.geom_size[og, 0] = spec["geom_size"][0]
    else:
        model.geom_size[og] = spec["geom_size"]
    model.body_mass[cand["body"]] = spec["mass"]
    model.geom_rgba[og] = [*spec["rgb"], 1.0]
    data.qpos[oa : oa + 3] = spec["obj_pos"]
    data.qpos[oa + 3 : oa + 7] = quat_from_yaw(spec["obj_yaw"])

    # Optional distractor placed away from both object and box
    if spec["use_distractor"] and spec["distractor"] is not None:
        dg = ctx["distractor_geom"]
        da = ctx["distractor_qadr"]
        dinfo = spec["distractor"]
        placed_d = False
        for _ in range(60):
            dx = float(rng.uniform(0.145, 0.285))
            dy = float(rng.uniform(-0.160, 0.160))
            if (
                np.hypot(dx - spec["obj_pos"][0], dy - spec["obj_pos"][1]) > 0.085
                and np.hypot(dx - spec["box_pos"][0], dy - spec["box_pos"][1]) > 0.125
            ):
                placed_d = True
                break
        if placed_d:
            model.geom_contype[dg] = 1
            model.geom_conaffinity[dg] = 1
            model.geom_size[dg] = dinfo["size"]
            model.geom_rgba[dg] = [*dinfo["rgb"], 1.0]
            dz = float(dinfo["size"][2] + 0.001)
            data.qpos[da : da + 3] = [dx, dy, dz]
            data.qpos[da + 3 : da + 7] = quat_from_yaw(float(rng.uniform(-1.0, 1.0)))

    # Box placement + procedural cardboard/label texture randomization
    ba = ctx["box_qadr"]
    data.qpos[ba : ba + 3] = spec["box_pos"]
    data.qpos[ba + 3 : ba + 7] = quat_from_yaw(spec["box_yaw"])
    shade = float(rng.uniform(0.75, 1.45))
    bot_rgb = np.clip(np.array([0.15, 0.12, 0.10]) * shade + rng.uniform(-0.02, 0.02, 3), 0.06, 0.35)
    model.geom_rgba[ctx["box_bottom"]] = [*bot_rgb, 1.0]

    # Reset textured geom rgba multipliers to neutral white (textures drive appearance!)
    model.geom_rgba[ctx["table_geom"]] = [1.0, 1.0, 1.0, 1.0]
    model.geom_rgba[ctx["floor_geom"]] = [1.0, 1.0, 1.0, 1.0]
    if spec["kind"] == "snack":
        model.geom_rgba[og] = [1.0, 1.0, 1.0, 1.0]
    for wg in ctx["box_walls"]:
        model.geom_rgba[wg] = [1.0, 1.0, 1.0, 1.0]

    randomize_procedural_textures(model, ctx, spec, rng)

    # Optional visual clutter stand + cables near table border (45% of episodes, non-colliding)
    if rng.uniform() < 0.45:
        cq = ctx["clutter_qadr"]
        cx = float(rng.uniform(0.14, 0.34))
        cy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.24, 0.32))
        data.qpos[cq : cq + 3] = [cx, cy, 0.008]
        data.qpos[cq + 3 : cq + 7] = quat_from_yaw(float(rng.uniform(-1.5, 1.5)))

    # Camera & lighting randomization around nominal calibrated pose (+ slight FOV jitter)
    model.cam_pos[:] = ctx["nominal_cam_pos"]
    model.cam_quat[:] = ctx["nominal_cam_quat"]
    model.cam_fovy[:] = ctx["nominal_cam_fovy"]
    fc = ctx["front_cam"]
    wc = ctx["wrist_cam"]
    model.cam_pos[fc] += rng.normal(0.0, [0.025, 0.025, 0.025])
    model.cam_pos[wc] += rng.normal(0.0, [0.005, 0.005, 0.005])
    model.cam_fovy[fc] = float(np.clip(ctx["nominal_cam_fovy"][fc] + rng.uniform(-3.5, 3.5), 42.0, 56.0))
    model.cam_fovy[wc] = float(np.clip(ctx["nominal_cam_fovy"][wc] + rng.uniform(-4.0, 4.0), 54.0, 72.0))
    for cid, deg_std in [(fc, 3.0), (wc, 3.5)]:
        ang = rng.normal(0.0, np.deg2rad(deg_std), 3)
        th = float(np.linalg.norm(ang))
        if th > 1e-9:
            dq = np.array([np.cos(th * 0.5), *(ang / th * np.sin(th * 0.5))])
            q_out = np.zeros(4)
            mujoco.mju_mulQuat(q_out, model.cam_quat[cid], dq)
            model.cam_quat[cid] = q_out

    model.light_pos[:] = ctx["nominal_light_pos"] + rng.normal(0.0, 0.14, model.light_pos.shape)
    ldir = ctx["nominal_light_dir"] + rng.normal(0.0, 0.12, model.light_dir.shape)
    ldir /= np.linalg.norm(ldir, axis=-1, keepdims=True) + 1e-9
    model.light_dir[:] = ldir
    diff_scale = float(rng.uniform(0.18, 0.50))
    amb_scale = float(rng.uniform(0.14, 0.32))
    model.light_diffuse[0] = [diff_scale, diff_scale, diff_scale]
    model.light_ambient[0] = [amb_scale, amb_scale, amb_scale]
    # Include soft overhead shadows in 40% of episodes to match real desk lighting
    model.light_castshadow[0] = 1 if rng.uniform() < 0.40 else 0


def count_jaw_contacts(model: mujoco.MjModel, data: mujoco.MjData, obj_geom: int) -> int:
    contacts = 0
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == obj_geom or c.geom2 == obj_geom:
            other = c.geom2 if c.geom1 == obj_geom else c.geom1
            bname = model.body(model.geom_bodyid[other]).name or ""
            if "gripper" in bname or "moving_jaw" in bname:
                contacts += 1
    return contacts


def collect_episode(
    ep_seed: int,
    kin: SO101Kinematics,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctx: dict,
    render_model: mujoco.MjModel | None,
    renderer: mujoco.Renderer | None,
    mode: str,
) -> tuple[dict | None, str]:
    rng = np.random.RandomState(ep_seed)
    spec = sample_episode_spec(rng, mode=mode)
    apply_domain_randomization(model, data, ctx, spec, rng)

    ox, oy, oz = spec["obj_pos"]
    bx, by, _ = spec["box_pos"]
    r_obj = float(np.hypot(ox, oy))
    # Pinch perpendicular to object's local Y axis (`obj_yaw` rotates local Y -> pinch yaw = obj_yaw)
    pinch_yaw = spec["obj_yaw"]
    approach_h = float(rng.uniform(0.050, 0.070))
    # Use near-vertical / slightly base-hooked grasp pitch (`max_tilt_deg=8.0` even at far reaches)
    # so `fixed_jaw` and `moving_jaw` stay level on the tabletop instead of pitching +15° forward
    # where `fixed_jaw` hits the snack 2.4 cm before `moving_jaw`!
    grasp_tilt_deg = 6.0 if r_obj < 0.22 else 9.0

    grip_open_deg = kin.grip_deg_for_gap(max(spec["grasp_w"] + 0.034, 0.058))
    grip_mid_deg = kin.grip_deg_for_gap(spec["grasp_w"] + 0.012)
    grip_close_deg = SIM_GRIP_CLOSE_DEG + 0.5  # -9.5 deg -> firm squeeze
    grip_release_deg = kin.grip_deg_for_gap(max(spec["grasp_w"] + 0.042, 0.068))

    # Fixed object-agnostic start pose (with broad random joint perturbation so any casual ready pose works!)
    q_home = np.clip(
        NEUTRAL_HOME_SIM_RAD[:5].astype(np.float64)
        + rng.uniform(np.deg2rad([-15.0, -10.0, -10.0, -10.0, -20.0]), np.deg2rad([15.0, 12.0, 12.0, 10.0, 20.0])),
        model.jnt_range[:5, 0],
        model.jnt_range[:5, 1],
    )
    g_start_deg = float(rng.uniform(-5.0, 35.0))

    q_pre, e_pre = kin.solve_ik(
        [ox, oy, oz + approach_h],
        pinch_yaw_rad=pinch_yaw,
        max_tilt_deg=grasp_tilt_deg,
        grip_deg=grip_open_deg,
        q_seed=q_home,
    )
    # Solve open-jaw hover & grasp at `grip_open_deg` / slightly closed so `q_grasp` never surges +1 cm forward while closing
    q_descend, e_descend = kin.solve_ik(
        [ox, oy, oz + 0.004],
        pinch_yaw_rad=pinch_yaw,
        max_tilt_deg=grasp_tilt_deg,
        grip_deg=grip_open_deg,
        q_seed=q_pre,
    )
    q_grasp, e_grasp = kin.solve_ik(
        [ox, oy, max(oz - 0.005, 0.004)],
        pinch_yaw_rad=pinch_yaw,
        max_tilt_deg=grasp_tilt_deg + 1.0,
        grip_deg=min(grip_mid_deg + 6.0, grip_open_deg),
        q_seed=q_descend,
    )
    q_lift, e_lift = kin.solve_ik(
        [ox, oy, oz + 0.085],
        pinch_yaw_rad=pinch_yaw,
        max_tilt_deg=25.0,
        grip_deg=5.0,
        q_seed=q_grasp,
    )
    q_raise, e_raise = kin.solve_ik(
        [0.5 * (ox + bx), 0.5 * (oy + by), 0.220],
        pinch_yaw_rad=float(np.arctan2(0.5 * (oy + by), max(0.5 * (ox + bx), 0.05))),
        max_tilt_deg=44.0,
        grip_deg=5.0,
        q_seed=q_lift,
    )
    # Align snack orientation with box opening while keeping `wrist_roll` small (`<= ~45 deg` on both sides)
    # by picking the `box_yaw +/- pi/2` (along 14.8 cm X) or `box_yaw` (along 12.8 cm Y) closer to natural `radial_yaw = +atan2(by, bx)`.
    radial_yaw = float(np.arctan2(by, max(bx, 0.05)))
    cand_yaws = [
        spec["box_yaw"] + 0.5 * np.pi,
        spec["box_yaw"] - 0.5 * np.pi,
        spec["box_yaw"],
        spec["box_yaw"] + np.pi,
    ]
    # Prefer long-axis alignment (`box_yaw +/- pi/2`) unless it twists >55 deg from natural zero-roll
    best_long = min(cand_yaws[:2], key=lambda a: abs(np.arctan2(np.sin(a - radial_yaw), np.cos(a - radial_yaw))))
    if abs(np.arctan2(np.sin(best_long - radial_yaw), np.cos(best_long - radial_yaw))) <= np.deg2rad(55.0):
        place_yaw = float(best_long)
    else:
        place_yaw = float(radial_yaw)
    q_over, e_over = kin.solve_ik(
        [bx, by, 0.212],
        pinch_yaw_rad=place_yaw,
        max_tilt_deg=48.0,
        grip_deg=5.0,
        q_seed=q_raise,
    )
    # Release at z=0.178m (jaw tips ~4.8 cm above 13 cm rim, cam_z=24.3 cm) so deep real boxes never snag
    # while snack drops cleanly inside before retreating.
    q_place, e_place = kin.solve_ik(
        [bx, by, 0.178],
        pinch_yaw_rad=place_yaw,
        max_tilt_deg=50.0,
        grip_deg=5.0,
        q_seed=q_over,
    )

    if max(e_pre, e_descend, e_grasp, e_lift) > 0.012 or max(e_raise, e_over, e_place) > 0.022:
        return None, "IK_ERR"

    # 0% miss_recovery: NEVER teach `recover_reopen` in simulation!
    # In V3/V4, even 8% `recover_reopen` caused real-world glossy wrist-cam frames holding a snack
    # to be misclassified as `miss_close_empty`, opening mid-air right after grasping (0/10 on real robot).
    miss_recovery_phases = []

    q_start = q_home
    g_start_rad = float(np.deg2rad(g_start_deg))

    data.qpos[:5] = q_start
    data.qpos[5] = g_start_rad
    data.ctrl[:5] = q_start
    data.ctrl[5] = g_start_rad
    mujoco.mj_forward(model, data)

    cand = ctx["candidates"][spec["kind"]]
    obj_bid = cand["body"]
    obj_gid = cand["geom"]
    box_bid = ctx["box_body"]

    # Settle 25 physics steps
    for _ in range(25):
        mujoco.mj_step(model, data)
    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        return None, "SETTLE_NAN"

    obj_init = data.xpos[obj_bid].copy()
    box_init = data.xpos[box_bid].copy()
    if np.linalg.norm(obj_init[:2] - np.array([ox, oy])) > 0.015:
        return None, "OBJ_DRIFT_INIT"

    if renderer is not None and render_model is not None:
        sync_renderer_model(model, render_model, renderer)

    speed_scale = float(rng.uniform(0.85, 1.15))
    if miss_recovery_phases:
        phases = [
            (q_tgt, g_tgt, dur * speed_scale, tag)
            for (q_tgt, g_tgt, dur, tag) in miss_recovery_phases
        ]
    else:
        phases = [
            (q_pre, grip_open_deg, 0.90 * speed_scale, "reach_pregrasp"),
        ]
    phases.extend([
        (q_descend, grip_open_deg, 0.50 * speed_scale, "descend"),
        (q_grasp, grip_close_deg, 0.55 * speed_scale, "close"),
        (q_lift, grip_close_deg, 0.65 * speed_scale, "lift"),
        (q_raise, grip_close_deg, 0.70 * speed_scale, "raise"),
        (q_over, grip_close_deg, 0.95 * speed_scale, "over_box"),
        (q_place, grip_close_deg, 0.60 * speed_scale, "place_down"),
        (q_place, grip_release_deg, 0.60 * speed_scale, "release"),
        (q_over, grip_release_deg, 0.45 * speed_scale, "retreat"),
    ])

    steps_per_frame = max(1, int(round(1.0 / (model.opt.timestep * FPS))))
    step_counter = 0
    grasp_contacts = 0
    lifted_ok = False

    states, actions, fronts, wrists = [], [], [], []
    fc_id, wc_id = ctx["front_cam"], ctx["wrist_cam"]

    for q_tgt, g_tgt_deg, dur, tag in phases:
        q0 = data.ctrl[:5].copy()
        g0 = float(data.ctrl[5])
        g1 = float(np.deg2rad(g_tgt_deg))
        nsteps = max(2, int(round(dur / model.opt.timestep)))

        for s in range(nsteps):
            # Smooth cosine interpolation between waypoints
            alpha = 0.5 * (1.0 - np.cos(np.pi * (s + 1) / nsteps))
            ctrl_q = np.clip(q0 + alpha * (q_tgt - q0), model.jnt_range[:5, 0], model.jnt_range[:5, 1])
            ctrl_g = g0 + alpha * (g1 - g0)
            data.ctrl[:5] = ctrl_q
            data.ctrl[5] = ctrl_g

            if step_counter % steps_per_frame == 0 and renderer is not None:
                st = data.qpos[:6].astype(np.float32).copy()
                ac = data.ctrl[:6].astype(np.float32).copy()
                renderer.update_scene(data, camera=fc_id)
                img_f = renderer.render().copy()
                renderer.update_scene(data, camera=wc_id)
                img_w = renderer.render().copy()
                states.append(st)
                actions.append(ac)
                fronts.append(img_f)
                wrists.append(img_w)

            mujoco.mj_step(model, data)
            step_counter += 1

            if tag == "close":
                grasp_contacts = max(grasp_contacts, count_jaw_contacts(model, data, obj_gid))

        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            return None, f"NAN_{tag.upper()}"
        if tag == "lift":
            lifted_ok = (data.xpos[obj_bid][2] - obj_init[2]) > 0.035

    obj_final = data.xpos[obj_bid].copy()
    box_final = data.xpos[box_bid].copy()
    box_disp = float(np.linalg.norm(box_final[:2] - box_init[:2]))
    dxy = obj_final[:2] - box_final[:2]
    cy, sy = np.cos(spec["box_yaw"]), np.sin(spec["box_yaw"])
    lx = dxy[0] * cy + dxy[1] * sy
    ly = -dxy[0] * sy + dxy[1] * cy

    in_box_xy = abs(lx) < 0.062 and abs(ly) < 0.052
    in_box_z = 0.004 < obj_final[2] < 0.115

    if grasp_contacts == 0:
        return None, "NO_GRASP_CONTACT"
    if not lifted_ok:
        return None, "NOT_LIFTED"
    if box_disp > 0.025:
        return None, "BOX_MOVED"
    if not (in_box_xy and in_box_z):
        return None, "MISS_BOX"

    return {
        "states": states,
        "actions": actions,
        "fronts": fronts,
        "wrists": wrists,
        "task": spec["task"],
        "kind": spec["kind"],
    }, "SUCCESS"


def parse_args():
    p = argparse.ArgumentParser(description="Collect domain-randomized SO-101 trajectories to LeRobot v3")
    p.add_argument("--n", type=int, default=200, help="Target number of successful episodes to collect")
    p.add_argument("--mode", choices=["snack", "mixed", "multi"], default="mixed",
                   help="snack: 100%% primary task; mixed: 75%% snack + 25%% multi-object; multi: 100%% multi-object")
    p.add_argument("--root", default="data/lerobot_so101_sim", help="Output LeRobot v3 dataset directory")
    p.add_argument("--repo-id", default="local/so101_snack_sim")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="Run physics + rendering check without writing dataset")
    p.add_argument("--no-render", action="store_true", help="Physics-only throughput check (implies --dry-run)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.no_render:
        args.dry_run = True

    kin = SO101Kinematics(DEFAULT_XML_PATH)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    ctx = build_scene_ids(model)

    render_model = None
    renderer = None
    if not args.no_render:
        render_model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        renderer = mujoco.Renderer(render_model, height=IMAGE_H, width=IMAGE_W)

    ds = None
    if not args.dry_run:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.utils import hw_to_dataset_features

        root_path = Path(args.root)
        if root_path.exists():
            raise FileExistsError(f"Output dataset directory already exists: {root_path}")
        joints_spec = {name: float for name in JOINT_NAMES_6}
        features = {
            **hw_to_dataset_features(joints_spec, "observation", use_video=True),
            **hw_to_dataset_features(joints_spec, "action", use_video=True),
            **hw_to_dataset_features({"front": (IMAGE_H, IMAGE_W, 3)}, "observation", use_video=True),
            **hw_to_dataset_features({"wrist": (IMAGE_H, IMAGE_W, 3)}, "observation", use_video=True),
        }
        ds = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=FPS,
            features=features,
            root=str(root_path),
            robot_type="so101",
            use_videos=True,
            vcodec="h264",
            streaming_encoding=True,
            encoder_threads=2,
        )
        print(f"Created LeRobot v3 dataset at: {root_path}")

    successes = 0
    attempts = 0
    max_attempts = max(args.n * 3, args.n + 20)
    reasons = Counter()
    tasks_seen = Counter()

    while successes < args.n and attempts < max_attempts:
        ep_seed = args.seed + attempts
        attempts += 1
        ep_data, reason = collect_episode(
            ep_seed, kin, model, data, ctx, render_model, renderer, mode=args.mode
        )
        reasons[reason] += 1
        if ep_data is None:
            print(f"[attempt {attempts}] seed={ep_seed} -> {reason}")
            continue

        successes += 1
        tasks_seen[ep_data["task"]] += 1
        n_frames = len(ep_data["states"])
        if ds is not None:
            for i in range(n_frames):
                ds.add_frame(
                    {
                        "observation.state": ep_data["states"][i],
                        "action": ep_data["actions"][i],
                        IMAGE_KEY_FRONT: ep_data["fronts"][i],
                        IMAGE_KEY_WRIST: ep_data["wrists"][i],
                        "task": ep_data["task"],
                    }
                )
            ds.save_episode()
        print(
            f"[{successes}/{args.n}] seed={ep_seed} OK ({n_frames}f) "
            f"kind={ep_data['kind']} task={ep_data['task']!r}"
        )

    if ds is not None:
        ds.finalize()
        print(f"\nFinalized LeRobot dataset: {args.root} (episodes={ds.meta.total_episodes}, frames={ds.meta.total_frames})")

    print("\n=== Collection Summary ===")
    print(f"Success: {successes}/{attempts} attempts ({100.0 * successes / max(1, attempts):.1f}%)")
    print("Outcome counts:", dict(reasons))
    print("Top tasks:", dict(tasks_seen.most_common(6)))


if __name__ == "__main__":
    main()

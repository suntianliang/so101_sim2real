#!/usr/bin/env python3
"""
SO-101 Real <-> Sim Calibration, Unit Mapping & Hardware Adapter.

Unifies joint angles and gripper angles between the MuJoCo official SO-101 model
(`so101_scene.xml`, radians) and the real SO-101 follower arm (`pysoarm`, degrees).

Real measured hardware specs (from user calibration):
  - 5-DoF arm joints (`pysoarm` degrees, calibrated with `calib/dawn_so101_follower.json`):
      [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]
  - Gripper full close: -62.0 deg
  - Gripper full open : +68.0 deg
  - User reference pre-grasp pose (5cm above snack, vertical down, jaws open):
      Reference real joint angles: [8.1, -87.1, 103.6, 73.5, 8.1] deg (from prior 2-link IK)
      Official CAD mesh IK pre-grasp at (x=0.155m, y=0.0m, z=0.065m): computed directly on
      `so101_scene.xml` via `goto_pregrasp.py` so simulation and real start from the exact same qpos.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_XML_PATH = PROJECT_DIR / "so101_scene.xml"
DEFAULT_CALIB_PATH = PROJECT_DIR / "calib" / "dawn_so101_follower.json"
DEFAULT_SERIAL_PORT = "/dev/tty.usbmodem5B910294151"

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
JOINT_NAMES_6 = [*JOINT_NAMES, "gripper"]

# Real gripper angle bounds (measured on hardware)
REAL_GRIP_CLOSE_DEG = -62.0
REAL_GRIP_OPEN_DEG = 68.0

# Sim gripper hinge bounds in `so101_scene.xml` (radians & degrees)
# At -10 deg (-0.1745 rad): jaw tip gap ~ 4 mm (firm squeeze on any >=5 mm object)
# At +70 deg (+1.2217 rad): jaw tip gap ~ 10.5 cm (wide open, matching real +68 deg)
SIM_GRIP_CLOSE_DEG = -10.0
SIM_GRIP_OPEN_DEG = 70.0
SIM_GRIP_CLOSE_RAD = float(np.deg2rad(SIM_GRIP_CLOSE_DEG))
SIM_GRIP_OPEN_RAD = float(np.deg2rad(SIM_GRIP_OPEN_DEG))

# Joint sign & zero-point offset (degrees) between real `pysoarm` and official `so101_scene.xml`:
#   sim_deg[i] = JOINT_SIGN[i] * real_deg[i] + JOINT_OFFSET_DEG[i]
# Because `so101_scene.xml` is derived from TheRobotStudio's `so101_new_calib.xml` (half-turn
# midpoint homing, matching `pysoarm` / LeRobot calibration), signs are all +1 and offsets default
# to 0.0 deg. Fine zero-point trim (within a few degrees) can be placed in JOINT_OFFSET_DEG if needed.
JOINT_SIGN = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
JOINT_OFFSET_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Primary task instruction (exact string requested by user)
PRIMARY_TASK = "pick up the snack and place it in the box"
LOCAL_VLM_META_DIR = PROJECT_DIR / "pretrained" / "smolvlm2_500m_meta"

# Fixed object-agnostic neutral ready pose (degrees in pysoarm space, radians in sim space).
# Starting from an object-INDEPENDENT pose (plus random start noise) ensures `observation.state`
# carries ZERO information about where the snack or box is placed on the table, forcing SmolVLA
# to visually locate both the object and the box from `front` + `wrist` cameras.
NEUTRAL_HOME_JOINTS_DEG = np.array([0.0, -72.0, 68.0, 72.0, 0.0], dtype=np.float64)
NEUTRAL_HOME_GRIP_DEG = -20.0
NEUTRAL_HOME_SIM_RAD = np.concatenate(
    [np.deg2rad(NEUTRAL_HOME_JOINTS_DEG), [np.deg2rad(15.8)]]
).astype(np.float32)


def load_local_smolvla_policy(ckpt_dir: str | Path, device: str = "cpu"):
    """Load a SmolVLA checkpoint completely offline across machines (Linux V100 <-> macOS Mac mini).

    Rewrites any stale machine-specific absolute paths (`vlm_model_name`, `tokenizer_name`,
    `pretrained_path`) inside `config.json` / `policy_preprocessor.json` in memory or overrides
    them to point to this machine's local `pretrained/smolvlm2_500m_meta` so `from_pretrained`
    never fails with `HFValidationError` when moving checkpoints from `/home/ubuntu/...` to `/Users/...`.
    """
    import os
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt_path = Path(ckpt_dir).expanduser().resolve()
    vlm_local = LOCAL_VLM_META_DIR.resolve()
    has_local_vlm = vlm_local.is_dir()
    if has_local_vlm:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    pcfg = PreTrainedConfig.from_pretrained(str(ckpt_path), local_files_only=has_local_vlm)
    if has_local_vlm or not Path(str(pcfg.vlm_model_name)).exists():
        if has_local_vlm:
            pcfg.vlm_model_name = str(vlm_local)
            pcfg.load_vlm_weights = False
    pcfg.device = str(device)
    pcfg.push_to_hub = False

    policy = SmolVLAPolicy.from_pretrained(
        str(ckpt_path), config=pcfg, local_files_only=has_local_vlm
    ).to(device).float().eval()
    _patch_vision_embeddings_457(policy)

    pre_overrides: dict = {"device_processor": {"device": str(device)}}
    if has_local_vlm:
        pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(vlm_local)}
    pre, post = make_pre_post_processors(
        policy.config, str(ckpt_path), preprocessor_overrides=pre_overrides
    )
    return policy, pre, post


def _patch_vision_embeddings_457(policy) -> None:
    """Ensure transformers>=5.x matches transformers 4.57.6 SmolVLMVisionEmbeddings position_ids.

    V100 training used transformers 4.57.6 (`idx / nb * (1 - 1e-6)` before bucketize), whereas
    transformers 5.x changed to `clamp(idx * (1/nb), max=1-1e-6)`, shifting 31/32 patch grid
    indices by +1 and degrading closed-loop accuracy from ~90% to ~50%.
    """
    import torch

    try:
        emb = policy.model.vlm_with_expert.vlm.model.vision_model.embeddings
    except AttributeError:
        return
    cls = type(emb)
    if getattr(cls, "_patched_457", False):
        return

    def _forward_457(self, pixel_values: torch.FloatTensor, patch_attention_mask: torch.BoolTensor) -> torch.Tensor:
        batch_size, _, max_im_h, max_im_w = pixel_values.shape
        patch_embeds = self.patch_embedding(pixel_values)
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        max_nb_patches_h, max_nb_patches_w = max_im_h // self.patch_size, max_im_w // self.patch_size
        boundaries = torch.arange(
            1 / self.num_patches_per_side, 1.0, 1 / self.num_patches_per_side, device=pixel_values.device
        )
        position_ids = torch.full(
            size=(batch_size, max_nb_patches_h * max_nb_patches_w), fill_value=0, device=pixel_values.device
        )
        for batch_idx, p_attn_mask in enumerate(patch_attention_mask):
            nb_patches_h = p_attn_mask[:, 0].sum()
            nb_patches_w = p_attn_mask[0].sum()
            h_indices = torch.arange(nb_patches_h, device=position_ids.device, dtype=pixel_values.dtype)
            w_indices = torch.arange(nb_patches_w, device=position_ids.device, dtype=pixel_values.dtype)
            fractional_coords_h = h_indices / nb_patches_h * (1 - 1e-6)
            fractional_coords_w = w_indices / nb_patches_w * (1 - 1e-6)
            bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
            bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
            pos_ids = (bucket_coords_h[:, None] * self.num_patches_per_side + bucket_coords_w).flatten()
            position_ids[batch_idx][p_attn_mask.view(-1)] = pos_ids
        return embeddings + self.position_embedding(position_ids)

    cls.forward = _forward_457
    cls._patched_457 = True


def sanitize_saved_checkpoints(root_dir: str | Path) -> int:
    """Rewrite machine-specific absolute paths inside saved `pretrained_model/` JSONs to portable IDs."""
    import json

    portable_vlm = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    count = 0
    root_p = Path(root_dir).expanduser()
    if not root_p.exists():
        return 0
    candidates = [root_p] if (root_p / "config.json").is_file() else list(root_p.rglob("pretrained_model"))
    for pm in candidates:
        cfg_file = pm / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text())
            changed = False
            if str(cfg.get("vlm_model_name", "")).startswith("/"):
                cfg["vlm_model_name"] = portable_vlm
                changed = True
            if str(cfg.get("pretrained_path", "")).startswith("/tmp/"):
                cfg["pretrained_path"] = "pretrained/smolvla_base"
                changed = True
            if cfg.get("push_to_hub") is not False:
                cfg["push_to_hub"] = False
                changed = True
            if changed:
                cfg_file.write_text(json.dumps(cfg, indent=4))
                count += 1
        pre_file = pm / "policy_preprocessor.json"
        if pre_file.is_file():
            pre = json.loads(pre_file.read_text())
            p_changed = False
            for step in pre.get("steps", []):
                if step.get("registry_name") == "tokenizer_processor":
                    tname = str(step.get("config", {}).get("tokenizer_name", ""))
                    if tname.startswith("/"):
                        step["config"]["tokenizer_name"] = portable_vlm
                        p_changed = True
            if p_changed:
                pre_file.write_text(json.dumps(pre, indent=2))
    return count


def real_grip_to_sim_rad(real_grip_deg: float) -> float:
    """Map real gripper angle [-62, +68] deg linearly to sim hinge [-10, +70] deg (in radians)."""
    t = (float(real_grip_deg) - REAL_GRIP_CLOSE_DEG) / (REAL_GRIP_OPEN_DEG - REAL_GRIP_CLOSE_DEG)
    t = float(np.clip(t, 0.0, 1.0))
    sim_deg = SIM_GRIP_CLOSE_DEG + t * (SIM_GRIP_OPEN_DEG - SIM_GRIP_CLOSE_DEG)
    return float(np.deg2rad(sim_deg))


def sim_rad_to_real_grip(sim_grip_rad: float) -> float:
    """Map sim gripper hinge (radians) back to real gripper command [-62, +68] deg."""
    sim_deg = float(np.rad2deg(sim_grip_rad))
    t = (sim_deg - SIM_GRIP_CLOSE_DEG) / (SIM_GRIP_OPEN_DEG - SIM_GRIP_CLOSE_DEG)
    t = float(np.clip(t, 0.0, 1.0))
    return float(REAL_GRIP_CLOSE_DEG + t * (REAL_GRIP_OPEN_DEG - REAL_GRIP_CLOSE_DEG))


def real_to_sim_state(real_joints_deg: np.ndarray, real_grip_deg: float) -> np.ndarray:
    """Convert real (5 arm deg, 1 grip deg) -> 6-D sim state (radians, float32)."""
    rj = np.asarray(real_joints_deg, dtype=np.float64).reshape(5)
    sim_deg = JOINT_SIGN * rj + JOINT_OFFSET_DEG
    sim_rad = np.deg2rad(sim_deg)
    sg = real_grip_to_sim_rad(real_grip_deg)
    return np.concatenate([sim_rad, [sg]]).astype(np.float32)


def sim_to_real_action(sim_action_rad: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert 6-D sim action (radians) -> (5 real arm deg, 1 real grip deg)."""
    sa = np.asarray(sim_action_rad, dtype=np.float64).reshape(-1)[:6]
    sim_deg = np.rad2deg(sa[:5])
    real_deg = (sim_deg - JOINT_OFFSET_DEG) / JOINT_SIGN
    real_grip = sim_rad_to_real_grip(sa[5])
    return real_deg.astype(np.float64), float(real_grip)


class RealArm:
    """Thin hardware wrapper around `pysoarm.SOArm` with optional step/EMA smoothing."""

    def __init__(
        self,
        port: str = DEFAULT_SERIAL_PORT,
        calibration: str | Path = DEFAULT_CALIB_PATH,
        enable_torque: bool = True,
    ):
        from pysoarm import SOArm
        from pysoarm.safety import SafetyLimits

        cal_path = Path(calibration)
        if not cal_path.is_absolute() and not cal_path.exists():
            cal_path = DEFAULT_CALIB_PATH
        self.arm = SOArm(
            port=port,
            calibration=str(cal_path),
            enable_torque=enable_torque,
            limits=SafetyLimits.for_role("follower", max_consecutive_failures=6),
        )
        self.arm.connect()

    def read_state(self) -> tuple[np.ndarray, float]:
        """Return (5-D arm joint angles in deg, gripper angle in deg)."""
        s = self.arm.read_once()
        return np.array(s.q_deg[:5], dtype=np.float64), float(s.q_deg[5])

    def read_full_state(self):
        """Return full `ArmState` snapshot (using pysoarm's 0.5s incremental health refresh)."""
        return self.arm.read_once()

    def read_temps_c(self) -> tuple[int, ...]:
        """Refresh and return per-motor temperatures in Celsius."""
        s = self.arm.read_once(health=True)
        return tuple(int(t) for t in s.temperature_c)

    def send_target(self, joints_deg: np.ndarray, grip_deg: float) -> None:
        goals = np.concatenate([np.asarray(joints_deg, dtype=np.float64).reshape(5), [float(grip_deg)]])
        self.arm.write_goal(goals)

    def move_to(self, q6_deg: np.ndarray, duration: float = 2.5) -> None:
        self.arm.move_to(list(np.asarray(q6_deg, dtype=np.float64).reshape(6)), duration=duration)

    def enable_torque(self) -> None:
        self.arm.enable_torque()

    def disable_torque(self) -> None:
        self.arm.disable_torque()

    def close(self) -> None:
        self.arm.stop()

    def print_status(self) -> None:
        j, g = self.read_state()
        sim = real_to_sim_state(j, g)
        print(f"real_joints_deg = {np.round(j, 2).tolist()}")
        print(f"real_grip_deg   = {g:.2f}  (close={REAL_GRIP_CLOSE_DEG}, open={REAL_GRIP_OPEN_DEG})")
        print(f"sim_state_rad   = {np.round(sim, 4).tolist()}")

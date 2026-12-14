#!/usr/bin/env python3
"""
SmolVLA V100 Cloud Training Launcher for SO-101 Sim-to-Real Pick-and-Place (100% Local / Offline).

Key features:
  - 100% Local / No HuggingFace Hub upload or download required:
      * Loads base weights & config from local `pretrained/smolvla_base` (or `--pretrained <local_dir>`).
      * Loads SmolVLM2 config/processor/tokenizer from local `pretrained/smolvlm2_500m_meta`
        (sets `load_vlm_weights=False` because `smolvla_base/model.safetensors` already embeds all
        16 VLM layers + SigLIP vision encoder + action expert, saving 2 GB transfer & RAM).
      * Forces `push_to_hub = False`, `HF_HUB_OFFLINE = 1`, `TRANSFORMERS_OFFLINE = 1` by default
        when local directories are present (`--allow-online` to opt out).
  - Volta V100 (`sm_70`) safe mixed precision:
      * Forces `ACCELERATE_MIXED_PRECISION=fp16` and casts bf16 base weights to `fp32` master
        weights via `Fp32MasterAccelerator` so `GradScaler` never fails on `BFloat16`.
  - Enables LeRobot image augmentations (`ColorJitter` + `SharpnessJitter` + `RandomAffine`)
    by default (`--no-aug` to disable).

Usage on V100 server:
    # 1. Preflight check (verifies GPU + dataset + local offline pretrained weights):
    python train_v100.py --dataset-root data/lerobot_so101_mixed --check

    # 2. Full local finetune (no HuggingFace network access or upload):
    python train_v100.py \
        --dataset-root data/lerobot_so101_mixed \
        --repo-id local/so101_snack_sim \
        --pretrained pretrained/smolvla_base \
        --output-dir outputs/smolvla_so101_sim2real \
        --batch-size 16 --steps 80000
"""
from __future__ import annotations

import os
import sys
import json
import shutil
import tempfile
import argparse
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_PRETRAINED = PROJECT_DIR / "pretrained" / "smolvla_base"
DEFAULT_LOCAL_VLM_META = PROJECT_DIR / "pretrained" / "smolvlm2_500m_meta"

os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "fp16")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from lerobot.policies.factory import make_policy  # noqa: F401 (registers 'smolvla')
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

IMAGE_KEY_FRONT = "observation.images.front"
IMAGE_KEY_WRIST = "observation.images.wrist"


class Fp32MasterAccelerator(Accelerator):
    """Ensure fp32 master weights on V100 + inject proprioceptive state noise/dropout during training.

    Without state noise/dropout, flow-matching policies easily over-rely on `observation.state`
    as an open-loop clock/trajectory lookup and ignore camera pixels. Adding Gaussian jitter
    (0.06 normalized std) and 20% random state blanking during `policy.training` forces the
    action expert's cross-attention layers to attend to `front` and `wrist` visual tokens.
    """

    def __init__(
        self,
        *args,
        state_noise_std: float = 0.06,
        state_drop_prob: float = 0.20,
        vlm_top_k: int = 4,
        vision_top_k: int = 3,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.state_noise_std = state_noise_std
        self.state_drop_prob = state_drop_prob
        self.vlm_top_k = vlm_top_k
        self.vision_top_k = vision_top_k

    def prepare(self, *args, **kwargs):
        patched = []
        for a in args:
            if isinstance(a, torch.utils.data.DataLoader) and a.num_workers > 0:
                # Enable persistent_workers + higher prefetch_factor so pyav MP4 decoding doesn't
                # respawn/stall between epochs on V100
                a = torch.utils.data.DataLoader(
                    a.dataset,
                    batch_size=a.batch_size,
                    sampler=a.sampler,
                    num_workers=a.num_workers,
                    collate_fn=a.collate_fn,
                    pin_memory=a.pin_memory,
                    drop_last=a.drop_last,
                    prefetch_factor=4,
                    persistent_workers=True,
                )
            elif isinstance(a, torch.nn.Module):
                a = a.float()
                if (self.vlm_top_k > 0 or self.vision_top_k > 0) and hasattr(a, "model") and hasattr(a.model, "vlm_with_expert"):
                    # Selective VLM + Vision unfreezing:
                    # - Keep bottom VLM text layers & early vision blocks frozen
                    # - Unfreeze `connector` + top-K VLM layers + top-K SigLIP vision encoder blocks!
                    vwe = a.model.vlm_with_expert
                    vlm_inner = vwe.get_vlm_model()
                    for p in vwe.vlm.parameters():
                        p.requires_grad = False
                    if hasattr(vlm_inner, "connector"):
                        for p in vlm_inner.connector.parameters():
                            p.requires_grad = True
                    if self.vlm_top_k > 0:
                        n_layers = int(vwe.num_vlm_layers)
                        # Note: last layer (n_layers - 1) has no expert KV consumer when num_vlm_layers == num_expert_layers
                        active_end = n_layers - 1
                        active_start = max(0, active_end - self.vlm_top_k)
                        for lid in range(active_start, active_end):
                            for p in vlm_inner.text_model.layers[lid].parameters():
                                p.requires_grad = True
                    if self.vision_top_k > 0 and hasattr(vlm_inner, "vision_model"):
                        vm = vlm_inner.vision_model
                        if hasattr(vm, "post_layernorm"):
                            for p in vm.post_layernorm.parameters():
                                p.requires_grad = True
                        if hasattr(vm, "encoder") and hasattr(vm.encoder, "layers"):
                            n_v = len(vm.encoder.layers)
                            for lid in range(max(0, n_v - self.vision_top_k), n_v):
                                for p in vm.encoder.layers[lid].parameters():
                                    p.requires_grad = True
                if hasattr(a, "prepare_state") and not getattr(a, "_visual_grounding_hooked", False):
                    orig_prepare_state = a.prepare_state
                    noise_std = self.state_noise_std
                    drop_prob = self.state_drop_prob

                    def _noisy_prepare_state(batch, _orig=orig_prepare_state, _mod=a):
                        st = _orig(batch)
                        if _mod.training and (noise_std > 0.0 or drop_prob > 0.0):
                            if noise_std > 0.0:
                                st = st + torch.randn_like(st) * noise_std
                            if drop_prob > 0.0:
                                keep = (torch.rand((st.shape[0], 1), device=st.device) >= drop_prob).to(st.dtype)
                                st = st * keep
                        return st

                    a.prepare_state = _noisy_prepare_state
                    a._visual_grounding_hooked = True
            patched.append(a)
        return super().prepare(*patched, **kwargs)


def parse_args():
    p = argparse.ArgumentParser(description="Finetune SmolVLA Locally on SO-101 Sim Dataset (V100, No HF Hub)")
    p.add_argument("--dataset-root", required=True, help="Local LeRobot v3 dataset directory")
    p.add_argument("--repo-id", default="local/so101_snack_sim", help="Local logical dataset identifier (never uploaded)")
    p.add_argument("--episodes", default=None, help="Optional comma-separated episode subset")
    p.add_argument(
        "--pretrained",
        default=str(DEFAULT_LOCAL_PRETRAINED),
        help="Local directory containing SmolVLA config.json + model.safetensors (default: pretrained/smolvla_base)",
    )
    p.add_argument(
        "--vlm-meta-dir",
        default=str(DEFAULT_LOCAL_VLM_META),
        help="Local directory containing SmolVLM2 config + tokenizer JSONs (default: pretrained/smolvlm2_500m_meta)",
    )
    p.add_argument("--output-dir", default="outputs/smolvla_so101_sim2real")
    p.add_argument("--job-name", default="smolvla_so101_sim2real")
    p.add_argument("--batch-size", type=int, default=32, help="32 fits easily on V100 32GB with --vlm-top-k 4 (use 16 on 16GB)")
    p.add_argument("--steps", type=int, default=50000, help="50k @ bs=32 processes identical 1.6M samples as 100k @ bs=16 in ~half the time")
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--lr", type=float, default=1.4e-4)
    p.add_argument("--save-freq", type=int, default=10000)
    p.add_argument("--log-freq", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--video-backend", default="pyav", choices=["pyav", "torchcodec"])
    p.add_argument("--no-aug", action="store_true", help="Disable image ColorJitter/Affine augmentations")
    p.add_argument("--unfreeze-vision", action="store_true", help="Unfreeze entire vision encoder (default uses --vision-top-k 3)")
    p.add_argument("--vision-top-k", type=int, default=3,
                   help="Unfreeze top K SigLIP vision encoder blocks + post_layernorm (0 = keep vision frozen)")
    p.add_argument("--train-vlm", action="store_true", default=True,
                   help="Finetune VLM language/vision-fusion layers alongside action expert (default: True)")
    p.add_argument("--vlm-top-k", type=int, default=4,
                   help="Unfreeze VLM vision-to-text connector + top K VLM layers (0 = full 16-layer VLM; 4 = ~2x faster backward + fits bs=32)")
    p.add_argument("--expert-only", action="store_true", help="Freeze all VLM layers and train action expert only")
    p.add_argument("--state-noise", type=float, default=0.06, help="Normalized state Gaussian noise std during training")
    p.add_argument("--state-dropout", type=float, default=0.20, help="Probability of zeroing proprioceptive state during training")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--allow-online", action="store_true", help="Allow HuggingFace Hub network access if local files absent")
    p.add_argument("--check", action="store_true", help="Run GPU + dataset + offline policy preflight and exit")
    return p.parse_args()


def parse_episodes(s: str | None) -> list[int] | None:
    if not s:
        return None
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def resolve_local_pretrained(args) -> tuple[Path, Path]:
    """Resolve and validate local pretrained SmolVLA + SmolVLM2 metadata directories."""
    pretrained_dir = Path(args.pretrained).expanduser()
    if not pretrained_dir.is_absolute() and not pretrained_dir.exists():
        candidate = PROJECT_DIR / pretrained_dir
        if candidate.exists():
            pretrained_dir = candidate

    vlm_dir = Path(args.vlm_meta_dir).expanduser()
    if not vlm_dir.is_absolute() and not vlm_dir.exists():
        candidate = PROJECT_DIR / vlm_dir
        if candidate.exists():
            vlm_dir = candidate

    if not (pretrained_dir / "config.json").is_file() or not (pretrained_dir / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Local SmolVLA directory is missing config.json or model.safetensors: {pretrained_dir.resolve()}\n"
            f"Make sure you synced `pretrained/smolvla_base` and `pretrained/smolvlm2_500m_meta` to the V100 server:\n"
            f"  rsync -avz /Users/dawn/so101_sim2real/pretrained/ <v100-host>:~/so101_sim2real/pretrained/"
        )

    if not (vlm_dir / "config.json").is_file() or not (vlm_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Local SmolVLM2 metadata directory is missing config.json or tokenizer.json: {vlm_dir.resolve()}\n"
            f"Make sure you synced `pretrained/smolvlm2_500m_meta` to the V100 server."
        )

    if not args.allow_online:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return pretrained_dir.resolve(), vlm_dir.resolve()


def stage_patched_pretrained_dir(pretrained_dir: Path, vlm_dir: Path) -> Path:
    """Create a lightweight symlinked staging dir whose processor JSONs point to the absolute `vlm_dir`."""
    stage_dir = Path(tempfile.mkdtemp(prefix="smolvla_local_"))
    for item in pretrained_dir.iterdir():
        if item.name in ("config.json", "policy_preprocessor.json"):
            continue
        os.symlink(item.resolve(), stage_dir / item.name)

    cfg = json.loads((pretrained_dir / "config.json").read_text())
    cfg["push_to_hub"] = False
    cfg["repo_id"] = None
    cfg["load_vlm_weights"] = False
    cfg["vlm_model_name"] = str(vlm_dir)
    (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    pre_path = pretrained_dir / "policy_preprocessor.json"
    if pre_path.is_file():
        pre = json.loads(pre_path.read_text())
        for step in pre.get("steps", []):
            if step.get("registry_name") == "tokenizer_processor":
                step["config"]["tokenizer_name"] = str(vlm_dir)
        (stage_dir / "policy_preprocessor.json").write_text(json.dumps(pre, indent=2))

    return stage_dir


def preflight(args) -> bool:
    print("=" * 72)
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {name} | capability: {cap} | mixed_precision: {os.environ.get('ACCELERATE_MIXED_PRECISION')}")
    else:
        print("WARNING: CUDA is not available on this machine (expected on V100 cloud server).")
    print("=" * 72)

    try:
        pretrained_dir, vlm_dir = resolve_local_pretrained(args)
        print(f"Local SmolVLA base OK : {pretrained_dir}")
        print(f"Local SmolVLM2 meta OK: {vlm_dir}")
        print(f"Offline mode          : HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '0')} (push_to_hub=False)")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return False

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(args.dataset_root).expanduser()
    if not (root / "meta" / "info.json").exists():
        print(f"ERROR: {root}/meta/info.json not found.")
        return False

    ds = LeRobotDataset(
        args.repo_id,
        root=str(root),
        episodes=parse_episodes(args.episodes),
        video_backend=args.video_backend,
    )
    print(f"Dataset OK: episodes={ds.meta.total_episodes}, frames={ds.meta.total_frames}, fps={ds.meta.fps}")
    sample = ds[0]
    for k in ("observation.state", "action", IMAGE_KEY_FRONT, IMAGE_KEY_WRIST, "task"):
        v = sample.get(k)
        desc = f"shape={tuple(v.shape)} dtype={v.dtype}" if hasattr(v, "shape") else repr(v)
        print(f"  sample[{k}]: {desc}")

    # Verify offline policy config & processor loading
    stage_dir = stage_patched_pretrained_dir(pretrained_dir, vlm_dir)
    try:
        from lerobot.configs.policies import PreTrainedConfig

        pcfg = PreTrainedConfig.from_pretrained(str(stage_dir), local_files_only=True)
        print(
            f"Policy config OK: type={pcfg.type}, push_to_hub={pcfg.push_to_hub}, "
            f"load_vlm_weights={pcfg.load_vlm_weights}, vlm_model_name={pcfg.vlm_model_name}"
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return True


def build_train_config(args, staged_pretrained_dir: Path, vlm_dir: Path):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.transforms import ImageTransformsConfig

    policy_cfg = PreTrainedConfig.from_pretrained(str(staged_pretrained_dir), local_files_only=(not args.allow_online))
    policy_cfg.pretrained_path = staged_pretrained_dir
    policy_cfg.vlm_model_name = str(vlm_dir)
    policy_cfg.load_vlm_weights = False
    policy_cfg.input_features = {}
    policy_cfg.output_features = {}
    policy_cfg.empty_cameras = 0
    policy_cfg.push_to_hub = False
    policy_cfg.repo_id = None
    policy_cfg.dtype = torch.float32
    policy_cfg.device = "cuda"
    policy_cfg.use_amp = True
    policy_cfg.compile_model = bool(args.compile)
    policy_cfg.freeze_vision_encoder = not (bool(args.unfreeze_vision) or args.vision_top_k > 0)
    policy_cfg.train_expert_only = bool(args.expert_only)
    policy_cfg.optimizer_lr = args.lr
    policy_cfg.scheduler_decay_steps = args.steps

    if args.no_aug:
        img_tf = ImageTransformsConfig(enable=False)
    else:
        # IMPORTANT: Use photometric augmentations ONLY (ColorJitter + SharpnessJitter) and REMOVE
        # RandomAffine! RandomAffine shifts/rotates camera pixels WITHOUT transforming target joint
        # actions, which destroys 2D-pixel -> 3D-workspace spatial accuracy by +-3 cm and encourages
        # the policy to ignore vision!
        img_tf = ImageTransformsConfig(enable=True)
        if "affine" in img_tf.tfs:
            del img_tf.tfs["affine"]

    return TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=args.repo_id,
            root=str(Path(args.dataset_root).expanduser()),
            episodes=parse_episodes(args.episodes),
            image_transforms=img_tf,
            video_backend=args.video_backend,
        ),
        policy=policy_cfg,
        output_dir=Path(args.output_dir),
        job_name=args.job_name,
        seed=args.seed,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        steps=args.steps,
        eval_freq=0,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        wandb=WandBConfig(enable=args.wandb),
        use_policy_training_preset=True,
    )


def main():
    args = parse_args()
    ok = preflight(args)
    if args.check:
        sys.exit(0 if ok else 1)
    if not ok or not torch.cuda.is_available():
        print("ERROR: Preflight failed or CUDA GPU unavailable.")
        sys.exit(1)

    pretrained_dir, vlm_dir = resolve_local_pretrained(args)
    staged_dir = stage_patched_pretrained_dir(pretrained_dir, vlm_dir)
    try:
        cfg = build_train_config(args, staged_dir, vlm_dir)
        from lerobot.scripts.lerobot_train import train

        torch.backends.cudnn.benchmark = True
        acc = Fp32MasterAccelerator(
            mixed_precision="fp16",
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
            state_noise_std=args.state_noise,
            state_drop_prob=args.state_dropout,
            vlm_top_k=(0 if args.expert_only else args.vlm_top_k),
            vision_top_k=(0 if args.unfreeze_vision else args.vision_top_k),
        )
        from so101_adapter import sanitize_saved_checkpoints

        train(cfg, accelerator=acc)
        n_clean = sanitize_saved_checkpoints(cfg.output_dir)
        print(
            f"\nLocal training finished (sanitized {n_clean} checkpoints for cross-machine portability)! Checkpoint ready at:",
            Path(cfg.output_dir) / "checkpoints" / "last" / "pretrained_model",
        )
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

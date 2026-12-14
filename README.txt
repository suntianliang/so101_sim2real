SO-101 Sim-to-Real SmolVLA Pipeline (MuJoCo -> V100 Training -> Mac mini 4 MLX Inference)
==========================================================================================

Project Root: /Users/dawn/so101_sim2real
Local Conda Env: /Users/dawn/miniconda3/envs/edp/bin/python

1. Architecture & Alignment Overview
------------------------------------
- `so101_scene.xml`: Official SO-101 CAD mesh & single-moving-jaw (`moving_jaw` hinge + `fixed_jaw`)
  MuJoCo scene with white PLA brackets, black STS3215 servos, black gripper fingers, white tabletop,
  ~14 cm open cardboard box, dual cameras (`front` + `wrist` on official CAD mount), Newton contact
  solver, and multi-object bodies (`snack_bar`, `cylinder_puck`, `horizontal_roll`, `distractor_obj`).
- `so101_adapter.py`: Direct joint angle mapping (`pysoarm` degrees <-> `so101_scene.xml` radians,
  all 5 joint signs +1, no ad-hoc +/-90 deg wrist_roll hack) and linear gripper travel mapping
  (real [-62 deg, +68 deg] <-> sim [-10 deg, +70 deg] in radians).
- `goto_pregrasp.py`: Solves 5-DoF IK for the exact midpoint between `fixed_jaw` tip and `moving_jaw`
  tip at the target aperture and moves the real SO-101 smoothly to `pre_grasp` (5 cm above snack).
- `check_sim2real_views.py`: Renders `calib/sim_env_ref.png`, `calib/sim_wrist_ref.png`, and a
  side-by-side `calib/sim_vs_real_grid.png` against real camera snapshots.
- `collect_sim_lerobot.py`: Domain-randomized expert trajectory generator streaming directly to
  LeRobot v3 H.264 MP4 datasets (`640x360` 16:9 @ 30 FPS). Supports `--mode snack` (100% primary
  prompt `"pick up the snack and place it in the box"`), `--mode mixed` (75% primary snack + 25%
  multi-object with color/shape labels & distractors for language generalization), and `--mode multi`.
- `train_v100.py` & `scripts/run_v100_pipeline.sh`: Volta V100 (`sm_70`) training launcher with
  `fp32` master weights + `fp16` AMP autocast + `ColorJitter`/`RandomAffine` visual augmentations.
- `export_to_mlx.py`: Converts V100 PyTorch `pretrained_model` checkpoints into self-contained
  Mac mini 4 MLX bundles (mixed `bfloat16`/`float32` safetensors + `norm_stats.json` + PyTorch
  bilinear `align_corners=False` image resize parity + `\n` prompt parity), with `--verify` check.
- `eval_openloop.py`: Server-side open-loop evaluator computing flow-matching loss, step-0 &
  50-step action-chunk MAE (degrees per joint), and gripper close/open phase accuracy across all
  saved step checkpoints (`--sweep-checkpoints`) so you select the best checkpoint before rollout.
- `eval_sim.py`: Closed-loop MuJoCo evaluation supporting both PyTorch (`--backend pt`) and
  Mac mini 4 MLX (`--backend mlx`).
- `infer_mac_mlx.py`: Asynchronous 30 Hz real-robot inference & multi-trial success-rate logger
  on Mac mini 4 (`~0.4 ms` foreground control tick, background 50-step MLX chunk generation).

2. Step-by-Step Workflow
------------------------

Step A — On V100 Cloud Server (100% Local / Offline Data Generation + SmolVLA Training)
  1) Upload `/Users/dawn/so101_sim2real` (including `pretrained/smolvla_base` & `pretrained/smolvlm2_500m_meta`)
     to your V100 server:
       rsync -avz --exclude 'data/' --exclude 'outputs/' --exclude 'output/' --exclude 'models/' \
         /Users/dawn/so101_sim2real/ ubuntu@<v100-host>:~/so101_sim2real/

  2) Run headless EGL collection (3000 episodes, pure snack with missed-grasp recovery + procedural textures)
     + completely offline V100 fp16 training (60k steps, unfreezing top-3 vision blocks + connector + top-4 VLM layers):
       cd ~/so101_sim2real
       bash scripts/run_v100_pipeline.sh

  3) Server-side 2-Stage Evaluation Gate (automatically run at the end of `run_v100_pipeline.sh`,
     or run manually before downloading ~1.8 GB weights to Mac mini 4):
       # Stage 1: Open-loop loss + 50-step action chunk MAE + visual sensitivity across all saved checkpoints
       python eval_openloop.py \
         --dataset-root data/lerobot_so101_fulltable_v3 \
         --checkpoints-root outputs/smolvla_so101_fulltable_v3/checkpoints \
         --sweep-checkpoints --num-samples 80

       # Stage 2: Closed-loop MuJoCo physics rollout success rate on 50 unseen seeds
       MUJOCO_GL=egl python eval_sim.py \
         --backend pt --device cuda \
         --checkpoint outputs/smolvla_so101_fulltable_v3/checkpoints/last/pretrained_model \
         --mode snack --n 50

Step B — On Mac mini 4 (MLX Export + Real-Robot Verification)
  1) Download `outputs/smolvla_so101_fulltable_v3/checkpoints/last/pretrained_model` (or the best step checkpoint) to `/Users/dawn/models/lerobot_so101_fulltable_v3`.

  2) Export to MLX bundle and verify numerical equivalence (cosine > 0.999):
       cd /Users/dawn/so101_sim2real
       /Users/dawn/miniconda3/envs/edp/bin/python export_to_mlx.py \
         --checkpoint /Users/dawn/models/lerobot_so101_fulltable_v3 \
         --output-dir /Users/dawn/models/smolvla_so101_mlx_v3 \
         --verify

  3) Verify MLX closed-loop simulation before real robot (deterministic zero-noise):
       /Users/dawn/miniconda3/envs/edp/bin/python eval_sim.py \
         --backend mlx --mlx-dir /Users/dawn/models/smolvla_so101_mlx_v3 \
         --mode snack --n 20

  4) Verify camera alignment before first physical rollout:
       /Users/dawn/miniconda3/envs/edp/bin/python infer_mac_mlx.py \
         --mlx-dir /Users/dawn/models/smolvla_so101_mlx_v3 \
         --env-cam 0 --wrist-cam 1 \
         --auto-home --max-steps 5 --save-frames calib/live_check_v3
       /Users/dawn/miniconda3/envs/edp/bin/python check_sim2real_views.py

  5) Run 10-trial real-robot evaluation:
       /Users/dawn/miniconda3/envs/edp/bin/python infer_mac_mlx.py \
         --mlx-dir /Users/dawn/models/smolvla_so101_mlx_v3 \
         --env-cam 0 --wrist-cam 1 \
         --task "pick up the snack and place it in the box" \
         --auto-home --num-trials 10

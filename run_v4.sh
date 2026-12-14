#!/usr/bin/env bash
set -euo pipefail
cd ~/so101_sim2real
export MUJOCO_GL=egl
PY=~/miniconda3/envs/mjx_cuda12/bin/python

echo "[V4] Step 1: Collecting 2500 clean domain-randomized episodes -> data/lerobot_so101_fulltable_v4"
$PY collect_sim_lerobot.py --n 2500 --mode snack --root data/lerobot_so101_fulltable_v4 --seed 40000

echo "[V4] Step 2: Training SmolVLA V4 (bs=32, steps=50000) -> outputs/smolvla_so101_fulltable_v4"
$PY train_v100.py \
  --dataset-root data/lerobot_so101_fulltable_v4 \
  --output-dir outputs/smolvla_so101_fulltable_v4 \
  --batch-size 32 --steps 50000 --save-freq 10000

echo "[V4] Step 3: Closed-loop MuJoCo eval (20 eps)"
$PY eval_sim.py \
  --backend pt \
  --checkpoint outputs/smolvla_so101_fulltable_v4/checkpoints/last/pretrained_model \
  --device cuda --mode snack --n 20

#!/usr/bin/env bash
set -euo pipefail
cd ~/so101_sim2real
export MUJOCO_GL=egl
PY=~/miniconda3/envs/mjx_cuda12/bin/python

echo "[V5] Step 1: Collecting 2000 0%-recover_reopen episodes -> data/lerobot_so101_fulltable_v5"
$PY collect_sim_lerobot.py --n 2000 --mode snack --root data/lerobot_so101_fulltable_v5 --seed 50000

echo "[V5] Step 2: Training SmolVLA V5 from clean smolvla_base (bs=32, steps=40000) -> outputs/smolvla_so101_fulltable_v5"
$PY train_v100.py \
  --dataset-root data/lerobot_so101_fulltable_v5 \
  --output-dir outputs/smolvla_so101_fulltable_v5 \
  --batch-size 32 --steps 40000 --save-freq 10000

echo "[V5] Step 3: Closed-loop MuJoCo eval (20 eps)"
$PY eval_sim.py \
  --backend pt \
  --checkpoint outputs/smolvla_so101_fulltable_v5/checkpoints/last/pretrained_model \
  --device cuda --mode snack --n 20

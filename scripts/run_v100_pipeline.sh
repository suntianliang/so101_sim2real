#!/usr/bin/env bash
# End-to-end V100 Cloud Pipeline: Headless EGL Data Collection + 100% Local SmolVLA fp16 Finetuning
# (Zero HuggingFace Hub downloads or uploads)
set -euo pipefail
cd "$(dirname "$0")/.."

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ACCELERATE_MIXED_PRECISION=fp16
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

DATASET_ROOT="${DATASET_ROOT:-data/lerobot_so101_fulltable_v3}"
NUM_EPISODES="${NUM_EPISODES:-3000}"
MODE="${MODE:-snack}"
PRETRAINED="${PRETRAINED:-pretrained/smolvla_base}"
VLM_META_DIR="${VLM_META_DIR:-pretrained/smolvlm2_500m_meta}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/smolvla_so101_fulltable_v3}"
BATCH_SIZE="${BATCH_SIZE:-32}"
STEPS="${STEPS:-60000}"

if [ ! -f "${DATASET_ROOT}/meta/info.json" ]; then
  echo "[1/4] Collecting ${NUM_EPISODES} domain-randomized episodes (mode=${MODE}) on V100 EGL..."
  python collect_sim_lerobot.py \
    --n "${NUM_EPISODES}" \
    --mode "${MODE}" \
    --root "${DATASET_ROOT}" \
    --repo-id "local/so101_snack_sim"
else
  echo "[1/4] Dataset already exists at ${DATASET_ROOT}, skipping collection."
fi

echo "[2/4] Finetuning SmolVLA locally on V100 (${STEPS} steps, batch_size=${BATCH_SIZE}, fp16, offline)..."
python train_v100.py \
  --dataset-root "${DATASET_ROOT}" \
  --repo-id "local/so101_snack_sim" \
  --pretrained "${PRETRAINED}" \
  --vlm-meta-dir "${VLM_META_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --steps "${STEPS}" \
  --save-freq 10000 \
  --video-backend pyav \
  "$@"

echo "[3/4] Running Open-Loop Loss & 50-Step Action Chunk MAE Evaluation across saved checkpoints..."
python eval_openloop.py \
  --dataset-root "${DATASET_ROOT}" \
  --repo-id "local/so101_snack_sim" \
  --checkpoints-root "${OUTPUT_DIR}/checkpoints" \
  --sweep-checkpoints \
  --num-samples 80 \
  --out-json "${OUTPUT_DIR}/eval_openloop_summary.json"

BEST_CKPT=$(python -c "import json; print(json.load(open('${OUTPUT_DIR}/eval_openloop_summary.json'))['best_checkpoint'])")
echo "[4/4] Running Closed-Loop MuJoCo Simulation Rollout Evaluation (50 unseen seeds) on best checkpoint: ${BEST_CKPT}"
python eval_sim.py \
  --backend pt \
  --device cuda \
  --checkpoint "${BEST_CKPT}" \
  --mode snack \
  --n 50 \
  --out-json "${OUTPUT_DIR}/eval_sim_summary.json"

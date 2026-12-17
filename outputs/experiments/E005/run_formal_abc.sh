#!/usr/bin/env bash
set -euo pipefail

cd /data2/user/zyq/projects/Resshift-E005

TORCHRUN=/data2/user/zyq/miniconda3/envs/resshift-e004/bin/torchrun
DATA_DIR=/data2/user/zyq/datasets/das_semisynthetic_v2a/data
LABEL_DIR=outputs/experiments/E005/regions_v1
EXP_ROOT=outputs/experiments/E005

export CUDA_VISIBLE_DEVICES=6,7
export OMP_NUM_THREADS=1

echo "=== [$(date -Is)] Starting E005 Formal Group A (a_full, 9000 steps) ==="
"$TORCHRUN" --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin_e005_a_full.json \
  --data-dir "$DATA_DIR" \
  --output-dir "$EXP_ROOT/run_a_full" \
  --device cuda --smoke-test 9000 2>&1 | tee "$EXP_ROOT/run_a_full_console.log"

echo "=== [$(date -Is)] Starting E005 Formal Group B (b_main, 9000 steps) ==="
"$TORCHRUN" --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin_e005_b_main.json \
  --data-dir "$DATA_DIR" \
  --output-dir "$EXP_ROOT/run_b_main" \
  --device cuda --smoke-test 9000 \
  --region-label-dir "$LABEL_DIR" 2>&1 | tee "$EXP_ROOT/run_b_main_console.log"

echo "=== [$(date -Is)] Starting E005 Formal Group C (c_main_weak, 9000 steps) ==="
"$TORCHRUN" --standalone --nproc-per-node=2 \
  --module scripts.training.train_das \
  --config configs/das_swin_e005_c_main_weak.json \
  --data-dir "$DATA_DIR" \
  --output-dir "$EXP_ROOT/run_c_main_weak" \
  --device cuda --smoke-test 9000 \
  --region-label-dir "$LABEL_DIR" 2>&1 | tee "$EXP_ROOT/run_c_main_weak_console.log"

echo "=== [$(date -Is)] All E005 formal runs completed ==="

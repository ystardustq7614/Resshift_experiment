#!/usr/bin/env bash
set -euo pipefail

GROUP="$1"
GPU_ID="$2"
RUN_DIR="$3"

cd /data2/user/zyq/projects/Resshift-E005

PYTHON=/data2/user/zyq/miniconda3/envs/resshift-e004/bin/python
SYN_PKG=/data2/user/zyq/datasets/das_semisynthetic_v2a
REAL_PKG=/data2/user/zyq/datasets/real_denoising_test_marked
EVAL_ROOT=outputs/experiments/E005/eval_best_20261217
CKPT="$RUN_DIR/checkpoints/best.pt"
REAL_PREP="$EVAL_ROOT/real_prepared"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export OMP_NUM_THREADS=1

echo "=== [$(date -Is)] [$GROUP] GPU=$GPU_ID: Starting synthetic test evaluate_das (best.pt) ==="
"$PYTHON" -m scripts.inference.evaluate_das \
  --checkpoint "$CKPT" \
  --data-dir "$SYN_PKG/data" \
  --split test \
  --output "$EVAL_ROOT/$GROUP/test/evaluation_results.json" \
  --device cuda --precision fp32 --seed 20261027

echo "=== [$(date -Is)] [$GROUP] Starting synthetic test score_e004 ==="
"$PYTHON" -m scripts.analysis.score_e004 synthetic \
  --eval-json "$EVAL_ROOT/$GROUP/test/evaluation_results.json" \
  --package-dir "$SYN_PKG" \
  --output-dir "$EVAL_ROOT/$GROUP/test_scores"

echo "=== [$(date -Is)] [$GROUP] GPU=$GPU_ID: Starting real predict_das (best.pt) ==="
"$PYTHON" -m scripts.inference.predict_das \
  --checkpoint "$CKPT" \
  --input "$REAL_PREP/event_inputs.npy" "$REAL_PREP/background_inputs.npy" \
  --output-dir "$EVAL_ROOT/$GROUP/real_pred" \
  --device cuda --precision fp32 --seed 20261027

echo "=== [$(date -Is)] [$GROUP] Starting real score_e004 ==="
"$PYTHON" -m scripts.analysis.score_e004 real \
  --metadata "$EVAL_ROOT/$GROUP/real_pred/inference_metadata.json" \
  --index "$REAL_PREP/input_index.json" \
  --package-dir "$REAL_PKG" \
  --output-dir "$EVAL_ROOT/$GROUP/real_scores"

echo "=== [$(date -Is)] [$GROUP] All evaluation & scoring completed ==="

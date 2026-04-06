#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
OUTPUT_ROOT="${1:-${ROOT_DIR}/data/real_depth_mixed_replay_v1}"
TRAIN_REPLAY_FACTOR="${TRAIN_REPLAY_FACTOR:-8}"
VAL_REPLAY_FACTOR="${VAL_REPLAY_FACTOR:-4}"
COPY_MODE="${COPY_MODE:-symlink}"

"${PYTHON_BIN}" "${ROOT_DIR}/scripts/build_mixed_replay_dataset.py" \
  --base-train-dir "${ROOT_DIR}/data/real_depth_suite_v1/train_samples_replacement" \
  --base-val-dir "${ROOT_DIR}/data/real_depth_suite_v1/val_samples_replacement" \
  --replay-train-dir "${ROOT_DIR}/data/real_depth_hardcase_v1/train_samples" \
  --replay-val-dir "${ROOT_DIR}/data/real_depth_hardcase_v1/val_samples" \
  --output-root "${OUTPUT_ROOT}" \
  --train-replay-factor "${TRAIN_REPLAY_FACTOR}" \
  --val-replay-factor "${VAL_REPLAY_FACTOR}" \
  --copy-mode "${COPY_MODE}"

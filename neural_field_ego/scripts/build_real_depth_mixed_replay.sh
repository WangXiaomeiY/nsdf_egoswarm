#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
LINK_MODE="${LINK_MODE:-symlink}"

TRAIN_BASE_DIR="${TRAIN_BASE_DIR:-${ROOT_DIR}/data/real_depth_suite_v1/train_samples_replacement}"
TRAIN_REPLAY_DIR="${TRAIN_REPLAY_DIR:-${ROOT_DIR}/data/real_depth_hardcase_v1/train_samples}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${ROOT_DIR}/data/real_depth_v1_mixed_replay/train_samples}"
TRAIN_REPLAY_REPEAT="${TRAIN_REPLAY_REPEAT:-24}"

VAL_BASE_DIR="${VAL_BASE_DIR:-${ROOT_DIR}/data/real_depth_suite_v1/val_samples_replacement}"
VAL_REPLAY_DIR="${VAL_REPLAY_DIR:-${ROOT_DIR}/data/real_depth_hardcase_v1/val_samples}"
VAL_OUTPUT_DIR="${VAL_OUTPUT_DIR:-${ROOT_DIR}/data/real_depth_v1_mixed_replay/val_samples}"
VAL_REPLAY_REPEAT="${VAL_REPLAY_REPEAT:-4}"

"${PYTHON_BIN}" "${ROOT_DIR}/scripts/build_mixed_replay_dataset.py" \
  --base-dir "${TRAIN_BASE_DIR}" \
  --replay-dir "${TRAIN_REPLAY_DIR}" \
  --output-dir "${TRAIN_OUTPUT_DIR}" \
  --replay-repeat "${TRAIN_REPLAY_REPEAT}" \
  --link-mode "${LINK_MODE}"

"${PYTHON_BIN}" "${ROOT_DIR}/scripts/build_mixed_replay_dataset.py" \
  --base-dir "${VAL_BASE_DIR}" \
  --replay-dir "${VAL_REPLAY_DIR}" \
  --output-dir "${VAL_OUTPUT_DIR}" \
  --replay-repeat "${VAL_REPLAY_REPEAT}" \
  --link-mode "${LINK_MODE}"

echo "[mixed-replay] ready: train=${TRAIN_OUTPUT_DIR} val=${VAL_OUTPUT_DIR}"

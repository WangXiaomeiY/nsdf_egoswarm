#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
VALIDATOR_PY="${VALIDATOR_PY:-${ROOT_DIR}/scripts/validate_real_data_manifest.py}"
CONFIG_PATH="${1:-${ROOT_DIR}/configs/train_replacement_field_real.yaml}"

TRAIN_RAW_DIR="${2:-${ROOT_DIR}/data/real_depth_suite/train_raw/raw}"
VAL_RAW_DIR="${3:-${ROOT_DIR}/data/real_depth_suite/val_raw/raw}"
TRAIN_OUT_DIR="${4:-${ROOT_DIR}/data/real_depth_suite/train_samples_replacement}"
VAL_OUT_DIR="${5:-${ROOT_DIR}/data/real_depth_suite/val_samples_replacement}"

python3 "${VALIDATOR_PY}" \
  "$(cd "$(dirname "${TRAIN_RAW_DIR}")" && pwd)/manifest.json" \
  "$(cd "$(dirname "${VAL_RAW_DIR}")" && pwd)/manifest.json"

"${PYTHON_BIN}" "${WORKSPACE_ROOT}/src/planner/learning_frontend/scripts/extract_labels.py" \
  "${TRAIN_RAW_DIR}" \
  "${TRAIN_OUT_DIR}" \
  --config "${CONFIG_PATH}"

"${PYTHON_BIN}" "${WORKSPACE_ROOT}/src/planner/learning_frontend/scripts/extract_labels.py" \
  "${VAL_RAW_DIR}" \
  "${VAL_OUT_DIR}" \
  --config "${CONFIG_PATH}"

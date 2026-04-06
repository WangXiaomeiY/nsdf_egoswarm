#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
VALIDATOR_PY="${VALIDATOR_PY:-${ROOT_DIR}/scripts/validate_real_data_manifest.py}"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"

VAE_CONFIG="${1:-configs/train_replacement_vae_real.yaml}"
FIELD_CONFIG="${2:-configs/train_replacement_field_real.yaml}"

DATA_SUITE_ROOT="${DATA_SUITE_ROOT:-${ROOT_DIR}/data/real_depth_suite_v1}"
TRAIN_REPLACEMENT_DIR="${DATA_SUITE_ROOT}/train_samples_replacement"
VAL_REPLACEMENT_DIR="${DATA_SUITE_ROOT}/val_samples_replacement"
TRAIN_MANIFEST="${DATA_SUITE_ROOT}/train_raw/manifest.json"
VAL_MANIFEST="${DATA_SUITE_ROOT}/val_raw/manifest.json"
if [[ ! -d "${TRAIN_REPLACEMENT_DIR}" || ! -d "${VAL_REPLACEMENT_DIR}" ]]; then
  echo "replacement dataset not found. Run ./scripts/build_replacement_dataset.sh first." >&2
  exit 1
fi

python3 "${VALIDATOR_PY}" "${TRAIN_MANIFEST}" "${VAL_MANIFEST}"

"${PYTHON_BIN}" -m src.train.train_vae --config "${VAE_CONFIG}"
"${PYTHON_BIN}" -m src.train.train_field --config "${FIELD_CONFIG}"

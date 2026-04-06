#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
OUTPUT_ROOT="${1:-$WORKSPACE_ROOT/neural_field_ego/data/real_depth_hardcase_v1_classic_teacher_multiseed}"
RUNS_ROOT="${OUTPUT_ROOT}/runs"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1,3,5,7}"
VAL_SEEDS="${VAL_SEEDS:-2,4,6}"
TRAIN_MAX_FRAMES="${TRAIN_MAX_FRAMES:-300}"
VAL_MAX_FRAMES="${VAL_MAX_FRAMES:-220}"
TIMEOUT_SEC="${TIMEOUT_SEC:-120}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-$WORKSPACE_ROOT/neural_field_ego/configs/train_real_depth_v1_hardcase_classic_teacher.yaml}"
COPY_MODE="${COPY_MODE:-symlink}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"

mkdir -p "$RUNS_ROOT"

normalize_seed_list() {
  local seed_csv="$1"
  local -n result_ref="$2"
  IFS=',' read -r -a raw_items <<< "$seed_csv"
  result_ref=()
  for item in "${raw_items[@]}"; do
    item="${item// /}"
    if [ -n "$item" ]; then
      result_ref+=("$item")
    fi
  done
}

run_seed_split() {
  local split="$1"
  local seed="$2"
  local run_root="$RUNS_ROOT/${split}_seed_${seed}"
  local sample_dir="$run_root/${split}_samples"
  local frame_list="$run_root/${split}_hard_cases.json"
  local raw_dir="$run_root/${split}/raw"
  local log_path="$run_root/${split}.log"
  local pipeline_status=0

  if [ "$SKIP_EXISTING" = "true" ] && [ -d "$sample_dir" ] && compgen -G "$sample_dir/sample_*.pt" > /dev/null; then
    echo "[planner-hardcase-multiseed] skip existing split=${split} seed=${seed} sample_dir=${sample_dir}"
    return 0
  fi

  echo "[planner-hardcase-multiseed] split=${split} seed=${seed} root=${run_root}"
  set +e
  if [ "$split" = "train" ]; then
    MODE=train-only \
      TRAIN_SEED="$seed" \
      TRAIN_MAX_FRAMES="$TRAIN_MAX_FRAMES" \
      VAL_MAX_FRAMES="$VAL_MAX_FRAMES" \
      TIMEOUT_SEC="$TIMEOUT_SEC" \
      EXTRACT_CONFIG="$EXTRACT_CONFIG" \
      "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/run_planner_hardcase_data_pipeline.sh" \
      "$run_root"
  else
    MODE=val-only \
      VAL_SEED="$seed" \
      TRAIN_MAX_FRAMES="$TRAIN_MAX_FRAMES" \
      VAL_MAX_FRAMES="$VAL_MAX_FRAMES" \
      TIMEOUT_SEC="$TIMEOUT_SEC" \
      EXTRACT_CONFIG="$EXTRACT_CONFIG" \
      "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/run_planner_hardcase_data_pipeline.sh" \
      "$run_root"
  fi
  pipeline_status=$?
  set -e

  if [ "$pipeline_status" -ne 0 ] && [ -d "$raw_dir" ] && compgen -G "$raw_dir/frame_*.npz" > /dev/null && [ -f "$log_path" ]; then
    echo "[planner-hardcase-multiseed] fallback salvage split=${split} seed=${seed}"
    "$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/mine_planner_hard_cases.py" \
      --log-file "$log_path" \
      --raw-dir "$raw_dir" \
      --output-json "$frame_list"
    if [ -f "$frame_list" ]; then
      local selected_count
      selected_count="$("$PYTHON_BIN" - <<PY
import json
from pathlib import Path
path = Path("$frame_list")
data = json.loads(path.read_text(encoding="utf-8"))
print(int(data.get("selected_frame_count", 0)))
PY
)"
      if [ "$selected_count" -gt 0 ]; then
        rm -rf "$sample_dir"
        mkdir -p "$sample_dir"
        PYTHONPATH="$WORKSPACE_ROOT/neural_field_ego" \
          "$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/extract_labels.py" \
          "$raw_dir" \
          "$sample_dir" \
          --config "$EXTRACT_CONFIG" \
          --frame-list "$frame_list"
        return 0
      fi
    fi
  fi

  if [ "$pipeline_status" -ne 0 ] && { [ ! -d "$raw_dir" ] || ! compgen -G "$raw_dir/frame_*.npz" > /dev/null; }; then
    echo "[planner-hardcase-multiseed] no raw frames for split=${split} seed=${seed}; skipping."
    return 0
  fi

  if [ "$pipeline_status" -ne 0 ] && [ -f "$frame_list" ]; then
    local selected_count
    selected_count="$("$PYTHON_BIN" - <<PY
import json
from pathlib import Path
path = Path("$frame_list")
data = json.loads(path.read_text(encoding="utf-8"))
print(int(data.get("selected_frame_count", 0)))
PY
)"
    if [ "$selected_count" -eq 0 ]; then
      echo "[planner-hardcase-multiseed] no selected hardcase frames for split=${split} seed=${seed}; skipping."
      return 0
    fi
  fi

  if [ "$pipeline_status" -ne 0 ]; then
    return "$pipeline_status"
  fi
}

declare -a train_seed_list
declare -a val_seed_list
declare -a train_source_args
declare -a val_source_args

normalize_seed_list "$TRAIN_SEEDS" train_seed_list
normalize_seed_list "$VAL_SEEDS" val_seed_list

if [ "${#train_seed_list[@]}" -eq 0 ]; then
  echo "TRAIN_SEEDS resolved to an empty list" >&2
  exit 2
fi
if [ "${#val_seed_list[@]}" -eq 0 ]; then
  echo "VAL_SEEDS resolved to an empty list" >&2
  exit 2
fi

for seed in "${train_seed_list[@]}"; do
  run_seed_split train "$seed"
  if [ -d "$RUNS_ROOT/train_seed_${seed}/train_samples" ] && compgen -G "$RUNS_ROOT/train_seed_${seed}/train_samples/sample_*.pt" > /dev/null; then
    train_source_args+=(--train-source-dir "$RUNS_ROOT/train_seed_${seed}/train_samples")
  else
    echo "[planner-hardcase-multiseed] train seed=${seed} produced no pooled samples"
  fi
done

for seed in "${val_seed_list[@]}"; do
  run_seed_split val "$seed"
  if [ -d "$RUNS_ROOT/val_seed_${seed}/val_samples" ] && compgen -G "$RUNS_ROOT/val_seed_${seed}/val_samples/sample_*.pt" > /dev/null; then
    val_source_args+=(--val-source-dir "$RUNS_ROOT/val_seed_${seed}/val_samples")
  else
    echo "[planner-hardcase-multiseed] val seed=${seed} produced no pooled samples"
  fi
done

if [ "${#train_source_args[@]}" -eq 0 ]; then
  echo "No train sample directories were produced." >&2
  exit 3
fi
if [ "${#val_source_args[@]}" -eq 0 ]; then
  echo "No val sample directories were produced." >&2
  exit 3
fi

"$PYTHON_BIN" "$WORKSPACE_ROOT/neural_field_ego/scripts/build_sample_pool.py" \
  --output-root "$OUTPUT_ROOT" \
  --copy-mode "$COPY_MODE" \
  "${train_source_args[@]}" \
  "${val_source_args[@]}"

echo "[planner-hardcase-multiseed] done. output_root=${OUTPUT_ROOT}"

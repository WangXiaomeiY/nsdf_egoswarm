#!/usr/bin/env bash
set -eo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
SUITE_ROOT="${1:-$WORKSPACE_ROOT/neural_field_ego/data/planner_grad_suite_manual}"
MODE="${MODE:-all}"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
TRAIN_SEED="${TRAIN_SEED:-1}"
VAL_SEED="${VAL_SEED:-2}"
TRAIN_MAX_FRAMES="${TRAIN_MAX_FRAMES:-80}"
VAL_MAX_FRAMES="${VAL_MAX_FRAMES:-40}"
RECORD_REQUIRE_DEPTH="${RECORD_REQUIRE_DEPTH:-true}"
RECORD_REQUIRE_PLAN_SUCCESS="${RECORD_REQUIRE_PLAN_SUCCESS:-true}"
RECORD_SAVE_EVERY_N_FRAMES="${RECORD_SAVE_EVERY_N_FRAMES:-1}"
RECORD_TIMEOUT_SEC="${RECORD_TIMEOUT_SEC:-90}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-$WORKSPACE_ROOT/neural_field_ego/configs/train_real_corridor_grad.yaml}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros_logs}"

mkdir -p "$SUITE_ROOT"

source /opt/ros/humble/setup.bash
if [ -f "$WORKSPACE_ROOT/install/setup.bash" ]; then
  source "$WORKSPACE_ROOT/install/setup.bash"
fi
set -u

record_split() {
  local split="$1"
  local seed="$2"
  local max_frames="$3"
  local split_root="$SUITE_ROOT/$split"

  mkdir -p "$SUITE_ROOT"
  rm -rf "$split_root"
  echo "[planner-grad] recording split=$split seed=$seed max_frames=$max_frames timeout=${RECORD_TIMEOUT_SEC}s"
  set +e
  timeout "${RECORD_TIMEOUT_SEC}s" ros2 launch learning_frontend dummy_ego_in_sim.launch.py \
    map_generator_seed:="$seed" \
    enable_data_recording:=true \
    record_output_root:="$SUITE_ROOT" \
    record_run_name:="$split" \
    record_require_depth:="$RECORD_REQUIRE_DEPTH" \
    record_require_plan_success:="$RECORD_REQUIRE_PLAN_SUCCESS" \
    record_max_frames:="$max_frames" \
    record_save_every_n_frames:="$RECORD_SAVE_EVERY_N_FRAMES"
  local launch_status=$?
  set -e

  if [ "$launch_status" -ne 0 ] && [ "$launch_status" -ne 124 ]; then
    echo "[planner-grad] ros2 launch failed for split=$split status=$launch_status" >&2
    return "$launch_status"
  fi

  if [ ! -f "$split_root/manifest.json" ]; then
    echo "[planner-grad] manifest missing after recording split=$split" >&2
    return 1
  fi

  python3 "$WORKSPACE_ROOT/neural_field_ego/scripts/validate_real_data_manifest.py" \
    "$split_root/manifest.json"
}

extract_split() {
  local split="$1"
  local raw_dir="$SUITE_ROOT/$split/raw"
  local out_dir="$SUITE_ROOT/${split}_samples"

  if [ ! -d "$raw_dir" ]; then
    echo "[planner-grad] skip extract for $split: raw dir not found: $raw_dir" >&2
    return 1
  fi

  rm -rf "$out_dir"
  mkdir -p "$out_dir"
  echo "[planner-grad] extracting split=$split config=$EXTRACT_CONFIG"
  PYTHONPATH="$WORKSPACE_ROOT/neural_field_ego" \
    "$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/extract_labels.py" \
    "$raw_dir" \
    "$out_dir" \
    --config "$EXTRACT_CONFIG"
}

case "$MODE" in
  all)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    extract_split train
    extract_split val
    ;;
  record)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    ;;
  extract)
    extract_split train
    extract_split val
    ;;
  train-only)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    extract_split train
    ;;
  val-only)
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    extract_split val
    ;;
  *)
    echo "Unsupported MODE=$MODE" >&2
    echo "Use MODE=all|record|extract|train-only|val-only" >&2
    exit 2
    ;;
esac

echo "[planner-grad] done. suite_root=$SUITE_ROOT"

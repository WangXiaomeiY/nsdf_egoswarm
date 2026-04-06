#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
SUITE_ROOT="${1:-$WORKSPACE_ROOT/neural_field_ego/data/real_depth_hardcase_v1}"
MODE="${MODE:-all}"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
TRAIN_SEED="${TRAIN_SEED:-1}"
VAL_SEED="${VAL_SEED:-2}"
TRAIN_MAX_FRAMES="${TRAIN_MAX_FRAMES:-600}"
VAL_MAX_FRAMES="${VAL_MAX_FRAMES:-180}"
TIMEOUT_SEC="${TIMEOUT_SEC:-90}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$WORKSPACE_ROOT/neural_field_ego/outputs/real_depth_v1_mixed_replay_grad_r4v2/best.pt}"
DIRECT_RUNTIME_ARTIFACT="${DIRECT_RUNTIME_ARTIFACT:-$WORKSPACE_ROOT/neural_field_ego/outputs/real_depth_v1_mixed_replay_grad_r4v2/query_runtime.pt}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-$WORKSPACE_ROOT/neural_field_ego/configs/train_real_depth_v1_hardcase_grad.yaml}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros_logs}"

mkdir -p "$SUITE_ROOT"

set +u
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
  local log_path="$SUITE_ROOT/${split}.log"

  rm -rf "$split_root"
  mkdir -p "$SUITE_ROOT"
  echo "[planner-hardcase] recording split=$split seed=$seed max_frames=$max_frames timeout=${TIMEOUT_SEC}s"
  set +e
  timeout "${TIMEOUT_SEC}s" ros2 launch learning_frontend dummy_ego_in_sim.launch.py \
    map_generator_seed:="$seed" \
    launch_rviz:=false \
    local_sensing_executable:=pcl_render_node \
    enable_neural_monitor:=true \
    use_neural_optimizer_guidance:=true \
    use_neural_safety_guard:=false \
    neural_checkpoint_path:="$CHECKPOINT_PATH" \
    neural_direct_query_safe_margin:=0.30 \
    neural_query_shadow_timeout:=1.0 \
    neural_max_consecutive_plan_failures:=120 \
    use_direct_neural_obstacle_term:=true \
    direct_neural_runtime_backend:=torchscript_query \
    direct_neural_checkpoint_path:="$DIRECT_RUNTIME_ARTIFACT" \
    direct_neural_time_sample_scale:=1.0 \
    direct_neural_weight_scale:=0.4 \
    direct_neural_reliability_penalty:=0.7 \
    direct_neural_support_target:=0.6 \
    direct_neural_distance_gate:=0.8 \
    direct_neural_distance_gate_scale:=0.12 \
    direct_neural_gradient_cap:=0.6 \
    direct_neural_error_soft_cap:=0.3 \
    direct_neural_trajectory_smoothing:=0.5 \
    direct_neural_lbfgs_curvature_coeff:=0.7 \
    direct_neural_lbfgs_max_linesearch:=80 \
    neural_support_uncertainty_penalty:=0.10 \
    neural_support_uncertainty_gain:=6.0 \
    enable_data_recording:=true \
    record_output_root:="$SUITE_ROOT" \
    record_run_name:="$split" \
    record_require_depth:=true \
    record_require_plan_success:=false \
    record_max_frames:="$max_frames" \
    record_save_every_n_frames:=1 \
    > "$log_path" 2>&1
  local launch_status=$?
  set -e

  if [ "$launch_status" -ne 0 ] && [ "$launch_status" -ne 124 ]; then
    echo "[planner-hardcase] ros2 launch failed for split=$split status=$launch_status" >&2
    return "$launch_status"
  fi
  for _ in 1 2 3 4 5; do
    if [ -f "$split_root/manifest.json" ]; then
      break
    fi
    sleep 1
  done
  if [ ! -f "$split_root/manifest.json" ]; then
    echo "[planner-hardcase] manifest missing after recording split=$split" >&2
    return 1
  fi
}

mine_split() {
  local split="$1"
  local split_root="$SUITE_ROOT/$split"
  local log_path="$SUITE_ROOT/${split}.log"
  local mine_json="$SUITE_ROOT/${split}_hard_cases.json"
  if [ ! -d "$split_root/raw" ]; then
    echo "[planner-hardcase] skip mine for $split: raw dir not found: $split_root/raw" >&2
    return 1
  fi
  if [ ! -f "$log_path" ]; then
    echo "[planner-hardcase] skip mine for $split: log not found: $log_path" >&2
    return 1
  fi
  echo "[planner-hardcase] mining split=$split"
  "$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/mine_planner_hard_cases.py" \
    --log-file "$log_path" \
    --raw-dir "$split_root/raw" \
    --output-json "$mine_json"
}

extract_split() {
  local split="$1"
  local split_root="$SUITE_ROOT/$split"
  local raw_dir="$split_root/raw"
  local out_dir="$SUITE_ROOT/${split}_samples"
  local frame_list="$SUITE_ROOT/${split}_hard_cases.json"
  if [ ! -d "$raw_dir" ]; then
    echo "[planner-hardcase] skip extract for $split: raw dir not found: $raw_dir" >&2
    return 1
  fi
  if [ ! -f "$frame_list" ]; then
    echo "[planner-hardcase] skip extract for $split: frame list not found: $frame_list" >&2
    return 1
  fi

  rm -rf "$out_dir"
  mkdir -p "$out_dir"
  echo "[planner-hardcase] extracting split=$split config=$EXTRACT_CONFIG"
  PYTHONPATH="$WORKSPACE_ROOT/neural_field_ego" \
    "$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/extract_labels.py" \
    "$raw_dir" \
    "$out_dir" \
    --config "$EXTRACT_CONFIG" \
    --frame-list "$frame_list"
}

case "$MODE" in
  all)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    mine_split train
    mine_split val
    extract_split train
    extract_split val
    ;;
  record)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    ;;
  mine)
    mine_split train
    mine_split val
    ;;
  extract)
    extract_split train
    extract_split val
    ;;
  train-only)
    record_split train "$TRAIN_SEED" "$TRAIN_MAX_FRAMES"
    mine_split train
    extract_split train
    ;;
  val-only)
    record_split val "$VAL_SEED" "$VAL_MAX_FRAMES"
    mine_split val
    extract_split val
    ;;
  *)
    echo "Unsupported MODE=$MODE" >&2
    echo "Use MODE=all|record|mine|extract|train-only|val-only" >&2
    exit 2
    ;;
esac

echo "[planner-hardcase] done. suite_root=$SUITE_ROOT"

#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
RAW_ROOT="${1:-/tmp/lf_dataset}"
RUN_NAME="${2:-run1}"
OUTPUT_DIR="${3:-$WORKSPACE_ROOT/neural_field_ego/data/from_sim/${RUN_NAME}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RECORD_REQUIRE_DEPTH="${RECORD_REQUIRE_DEPTH:-true}"
RECORD_REQUIRE_PLAN_SUCCESS="${RECORD_REQUIRE_PLAN_SUCCESS:-true}"
RECORD_MAX_FRAMES="${RECORD_MAX_FRAMES:-800}"
RECORD_SAVE_EVERY_N_FRAMES="${RECORD_SAVE_EVERY_N_FRAMES:-3}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros_logs}"

source /opt/ros/humble/setup.bash
if [ -f "$WORKSPACE_ROOT/install/setup.bash" ]; then
  source "$WORKSPACE_ROOT/install/setup.bash"
fi

ros2 launch learning_frontend dummy_ego_in_sim.launch.py \
  enable_data_recording:=true \
  record_output_root:="$RAW_ROOT" \
  record_run_name:="$RUN_NAME" \
  record_require_depth:="$RECORD_REQUIRE_DEPTH" \
  record_require_plan_success:="$RECORD_REQUIRE_PLAN_SUCCESS" \
  record_max_frames:="$RECORD_MAX_FRAMES" \
  record_save_every_n_frames:="$RECORD_SAVE_EVERY_N_FRAMES"

python3 "$WORKSPACE_ROOT/neural_field_ego/scripts/validate_real_data_manifest.py" \
  "$RAW_ROOT/$RUN_NAME/manifest.json"

"$PYTHON_BIN" "$WORKSPACE_ROOT/src/planner/learning_frontend/scripts/extract_labels.py" \
  "$RAW_ROOT/$RUN_NAME/raw" \
  "$OUTPUT_DIR"

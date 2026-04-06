#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
SUITE_ROOT="${1:-${ROOT_DIR}/data/real_depth_suite_pilot}"
MODE="${MODE:-all}"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
VALIDATOR_PY="${VALIDATOR_PY:-${ROOT_DIR}/scripts/validate_real_data_manifest.py}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-${ROOT_DIR}/configs/train_replacement_field_real.yaml}"

TRAIN_SEED="${TRAIN_SEED:-101}"
VAL_SEED="${VAL_SEED:-201}"
TEST_SEED="${TEST_SEED:-301}"

TRAIN_MAX_FRAMES="${TRAIN_MAX_FRAMES:-150}"
VAL_MAX_FRAMES="${VAL_MAX_FRAMES:-60}"
TEST_MAX_FRAMES="${TEST_MAX_FRAMES:-60}"

RECORD_REQUIRE_DEPTH="${RECORD_REQUIRE_DEPTH:-true}"
RECORD_REQUIRE_PLAN_SUCCESS="${RECORD_REQUIRE_PLAN_SUCCESS:-true}"
RECORD_SAVE_EVERY_N_FRAMES="${RECORD_SAVE_EVERY_N_FRAMES:-1}"
RECORD_TIMEOUT_SEC="${RECORD_TIMEOUT_SEC:-180}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros_logs}"
LOCAL_SENSING_EXECUTABLE="${LOCAL_SENSING_EXECUTABLE:-pcl_render_node}"

mkdir -p "${SUITE_ROOT}"

set +u
source /opt/ros/humble/setup.bash
if [ -f "${WORKSPACE_ROOT}/install/setup.bash" ]; then
  source "${WORKSPACE_ROOT}/install/setup.bash"
fi
set -u

if ! ros2 pkg executables local_sensing | awk '{print $2}' | grep -qx "${LOCAL_SENSING_EXECUTABLE}"; then
  echo "[real-depth-pilot] required local_sensing executable '${LOCAL_SENSING_EXECUTABLE}' is unavailable." >&2
  echo "[real-depth-pilot] strict real-depth recording requires a true depth renderer build, not the pointcloud fallback." >&2
  exit 1
fi

LOCAL_SENSING_BIN="${WORKSPACE_ROOT}/install/local_sensing/lib/local_sensing/${LOCAL_SENSING_EXECUTABLE}"
if [ ! -x "${LOCAL_SENSING_BIN}" ]; then
  echo "[real-depth-pilot] executable not found or not executable: ${LOCAL_SENSING_BIN}" >&2
  exit 1
fi

if [ "${LOCAL_SENSING_EXECUTABLE}" = "pcl_render_node" ]; then
  if ! strings "${LOCAL_SENSING_BIN}" | grep -q "camera_pose"; then
    echo "[real-depth-pilot] ${LOCAL_SENSING_BIN} does not expose depth-renderer publishers." >&2
    echo "[real-depth-pilot] it looks like a pointcloud-only fallback or stale binary, not a true depth renderer build." >&2
    exit 1
  fi
fi

record_split() {
  local split="$1"
  local seed="$2"
  local max_frames="$3"
  local run_name="${split}_raw"
  local split_root="${SUITE_ROOT}/${run_name}"

  rm -rf "${split_root}"
  echo "[real-depth-pilot] recording split=${split} seed=${seed} max_frames=${max_frames} timeout=${RECORD_TIMEOUT_SEC}s"
  set +e
  timeout "${RECORD_TIMEOUT_SEC}s" ros2 launch learning_frontend dummy_ego_in_sim.launch.py \
    map_generator_seed:="${seed}" \
    local_sensing_executable:="${LOCAL_SENSING_EXECUTABLE}" \
    enable_data_recording:=true \
    record_output_root:="${SUITE_ROOT}" \
    record_run_name:="${run_name}" \
    record_require_depth:="${RECORD_REQUIRE_DEPTH}" \
    record_require_plan_success:="${RECORD_REQUIRE_PLAN_SUCCESS}" \
    record_max_frames:="${max_frames}" \
    record_save_every_n_frames:="${RECORD_SAVE_EVERY_N_FRAMES}"
  local launch_status=$?
  set -e

  if [ "${launch_status}" -ne 0 ] && [ "${launch_status}" -ne 124 ]; then
    echo "[real-depth-pilot] ros2 launch failed for split=${split} status=${launch_status}" >&2
    return "${launch_status}"
  fi

  if [ ! -f "${split_root}/manifest.json" ]; then
    echo "[real-depth-pilot] manifest missing after recording split=${split}" >&2
    return 1
  fi

  python3 "${VALIDATOR_PY}" "${split_root}/manifest.json"
}

extract_split() {
  local split="$1"
  local raw_root="${SUITE_ROOT}/${split}_raw"
  local raw_dir="${raw_root}/raw"
  local out_dir="${SUITE_ROOT}/${split}_samples_replacement"

  if [ ! -d "${raw_dir}" ]; then
    echo "[real-depth-pilot] skip extract for ${split}: raw dir not found: ${raw_dir}" >&2
    return 1
  fi

  python3 "${VALIDATOR_PY}" "${raw_root}/manifest.json"
  rm -rf "${out_dir}"
  echo "[real-depth-pilot] extracting split=${split} config=${EXTRACT_CONFIG}"
  PYTHONPATH="${ROOT_DIR}" \
    "${PYTHON_BIN}" "${WORKSPACE_ROOT}/src/planner/learning_frontend/scripts/extract_labels.py" \
    "${raw_dir}" \
    "${out_dir}" \
    --config "${EXTRACT_CONFIG}"
}

show_summary() {
  local manifest_path
  for manifest_path in \
    "${SUITE_ROOT}/train_raw/manifest.json" \
    "${SUITE_ROOT}/val_raw/manifest.json" \
    "${SUITE_ROOT}/test_raw/manifest.json"; do
    if [ -f "${manifest_path}" ]; then
      python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); print(f"[real-depth-pilot] {p}: saved_frames={d.get(\"saved_frames\")} saved_with_depth={d.get(\"saved_with_depth\")} require_depth={d.get(\"require_depth\")} require_plan_success={d.get(\"require_plan_success\")}")' "${manifest_path}"
    fi
  done
}

case "${MODE}" in
  all)
    record_split train "${TRAIN_SEED}" "${TRAIN_MAX_FRAMES}"
    record_split val "${VAL_SEED}" "${VAL_MAX_FRAMES}"
    record_split test "${TEST_SEED}" "${TEST_MAX_FRAMES}"
    extract_split train
    extract_split val
    extract_split test
    ;;
  record)
    record_split train "${TRAIN_SEED}" "${TRAIN_MAX_FRAMES}"
    record_split val "${VAL_SEED}" "${VAL_MAX_FRAMES}"
    record_split test "${TEST_SEED}" "${TEST_MAX_FRAMES}"
    ;;
  extract)
    extract_split train
    extract_split val
    extract_split test
    ;;
  train-val)
    record_split train "${TRAIN_SEED}" "${TRAIN_MAX_FRAMES}"
    record_split val "${VAL_SEED}" "${VAL_MAX_FRAMES}"
    extract_split train
    extract_split val
    ;;
  test-only)
    record_split test "${TEST_SEED}" "${TEST_MAX_FRAMES}"
    extract_split test
    ;;
  *)
    echo "Unsupported MODE=${MODE}" >&2
    echo "Use MODE=all|record|extract|train-val|test-only" >&2
    exit 2
    ;;
esac

show_summary
echo "[real-depth-pilot] done. suite_root=${SUITE_ROOT}"

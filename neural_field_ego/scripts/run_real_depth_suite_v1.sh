#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${ROOT_DIR}/.." && pwd)"
SUITE_ROOT="${1:-${ROOT_DIR}/data/real_depth_suite_v1}"
RUNS_ROOT="${SUITE_ROOT}/_runs"
MODE="${MODE:-all}"
PYTHON_BIN="${PYTHON_BIN:-/home/wxm/miniconda3/envs/sdf/bin/python}"
VALIDATOR_PY="${VALIDATOR_PY:-${ROOT_DIR}/scripts/validate_real_data_manifest.py}"
AGGREGATE_PY="${AGGREGATE_PY:-${ROOT_DIR}/scripts/aggregate_real_depth_runs.py}"
REPAIR_PY="${REPAIR_PY:-${ROOT_DIR}/scripts/repair_real_data_manifest.py}"
EXTRACT_CONFIG="${EXTRACT_CONFIG:-${ROOT_DIR}/configs/train_replacement_field_real.yaml}"

LOCAL_SENSING_EXECUTABLE="${LOCAL_SENSING_EXECUTABLE:-pcl_render_node}"
RECORD_REQUIRE_DEPTH="${RECORD_REQUIRE_DEPTH:-true}"
RECORD_REQUIRE_PLAN_SUCCESS="${RECORD_REQUIRE_PLAN_SUCCESS:-true}"
RECORD_SAVE_EVERY_N_FRAMES="${RECORD_SAVE_EVERY_N_FRAMES:-1}"
RECORD_TIMEOUT_SEC="${RECORD_TIMEOUT_SEC:-90}"
FRAMES_PER_TRAIN_SEED="${FRAMES_PER_TRAIN_SEED:-150}"
FRAMES_PER_VAL_SEED="${FRAMES_PER_VAL_SEED:-150}"
FRAMES_PER_TEST_SEED="${FRAMES_PER_TEST_SEED:-150}"
FORCE_RERECORD="${FORCE_RERECORD:-false}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros_logs_real_depth_suite_v1}"

TRAIN_SEEDS=(${TRAIN_SEEDS:-101 102 103 104 105 106 107 108})
VAL_SEEDS=(${VAL_SEEDS:-201 202})
TEST_SEEDS=(${TEST_SEEDS:-301 302})

mkdir -p "${SUITE_ROOT}" "${RUNS_ROOT}"

set +u
source /opt/ros/humble/setup.bash
if [ -f "${WORKSPACE_ROOT}/install/setup.bash" ]; then
  source "${WORKSPACE_ROOT}/install/setup.bash"
fi
set -u

if ! ros2 pkg executables local_sensing | awk '{print $2}' | grep -qx "${LOCAL_SENSING_EXECUTABLE}"; then
  echo "[real-depth-suite-v1] missing local_sensing executable: ${LOCAL_SENSING_EXECUTABLE}" >&2
  exit 1
fi

LOCAL_SENSING_BIN="${WORKSPACE_ROOT}/install/local_sensing/lib/local_sensing/${LOCAL_SENSING_EXECUTABLE}"
if [ ! -x "${LOCAL_SENSING_BIN}" ]; then
  echo "[real-depth-suite-v1] executable not found: ${LOCAL_SENSING_BIN}" >&2
  exit 1
fi

if [ "${LOCAL_SENSING_EXECUTABLE}" = "pcl_render_node" ]; then
  RENDERER_SYMBOLS="$(strings "${LOCAL_SENSING_BIN}" | grep -E "camera_pose|colordepth" || true)"
  if [ -z "${RENDERER_SYMBOLS}" ]; then
    echo "[real-depth-suite-v1] ${LOCAL_SENSING_BIN} is not a true depth renderer build." >&2
    exit 1
  fi
fi

record_one_seed() {
  local split="$1"
  local seed="$2"
  local max_frames="$3"
  local split_runs_root="${RUNS_ROOT}/${split}"
  local run_name="${split}_s${seed}"
  local output_root="${split_runs_root}"
  local run_root="${output_root}/${run_name}"

  mkdir -p "${split_runs_root}"
  if [ "${FORCE_RERECORD}" != "true" ] && [ -f "${run_root}/manifest.json" ]; then
    if python3 "${VALIDATOR_PY}" "${run_root}/manifest.json" >/dev/null 2>&1; then
      echo "[real-depth-suite-v1] skip existing valid run split=${split} seed=${seed}"
      return 0
    fi
  fi
  rm -rf "${run_root}"

  echo "[real-depth-suite-v1] recording split=${split} seed=${seed} frames=${max_frames}"
  set +e
  timeout "${RECORD_TIMEOUT_SEC}s" ros2 launch learning_frontend dummy_ego_in_sim.launch.py \
    map_generator_seed:="${seed}" \
    local_sensing_executable:="${LOCAL_SENSING_EXECUTABLE}" \
    enable_data_recording:=true \
    record_output_root:="${output_root}" \
    record_run_name:="${run_name}" \
    record_require_depth:="${RECORD_REQUIRE_DEPTH}" \
    record_require_plan_success:="${RECORD_REQUIRE_PLAN_SUCCESS}" \
    record_max_frames:="${max_frames}" \
    record_save_every_n_frames:="${RECORD_SAVE_EVERY_N_FRAMES}"
  local launch_status=$?
  set -e

  if [ "${launch_status}" -ne 0 ] && [ "${launch_status}" -ne 124 ]; then
    echo "[real-depth-suite-v1] ros2 launch failed split=${split} seed=${seed} status=${launch_status}" >&2
    return "${launch_status}"
  fi

  if ! python3 "${VALIDATOR_PY}" "${run_root}/manifest.json"; then
    echo "[real-depth-suite-v1] manifest invalid after launch, attempting raw-based repair for split=${split} seed=${seed}"
    "${PYTHON_BIN}" "${REPAIR_PY}" "${run_root}"
    python3 "${VALIDATOR_PY}" "${run_root}/manifest.json"
  fi
}

record_split_runs() {
  local split="$1"
  local frames_per_seed="$2"
  shift 2
  local seeds=("$@")
  local seed
  for seed in "${seeds[@]}"; do
    record_one_seed "${split}" "${seed}" "${frames_per_seed}"
  done
}

aggregate_split() {
  local split="$1"
  shift
  local seeds=("$@")
  local run_roots=()
  local seed

  for seed in "${seeds[@]}"; do
    run_roots+=("${RUNS_ROOT}/${split}/${split}_s${seed}")
  done

  "${PYTHON_BIN}" "${AGGREGATE_PY}" \
    --split "${split}" \
    --output-root "${SUITE_ROOT}" \
    "${run_roots[@]}"

  python3 "${VALIDATOR_PY}" "${SUITE_ROOT}/${split}_raw/manifest.json"
}

extract_split() {
  local split="$1"
  local raw_root="${SUITE_ROOT}/${split}_raw"
  local raw_dir="${raw_root}/raw"
  local out_dir="${SUITE_ROOT}/${split}_samples_replacement"

  python3 "${VALIDATOR_PY}" "${raw_root}/manifest.json"
  rm -rf "${out_dir}"
  echo "[real-depth-suite-v1] extracting split=${split}"
  PYTHONPATH="${ROOT_DIR}" \
    "${PYTHON_BIN}" "${WORKSPACE_ROOT}/src/planner/learning_frontend/scripts/extract_labels.py" \
    "${raw_dir}" \
    "${out_dir}" \
    --config "${EXTRACT_CONFIG}"
}

show_summary() {
  local split
  for split in train val test; do
    if [ -f "${SUITE_ROOT}/${split}_raw/manifest.json" ]; then
      python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); print(f"[real-depth-suite-v1] {p}: runs={d.get(\"num_runs\")} saved_frames={d.get(\"saved_frames\")} saved_with_depth={d.get(\"saved_with_depth\")}")' "${SUITE_ROOT}/${split}_raw/manifest.json"
    fi
  done
}

case "${MODE}" in
  all)
    record_split_runs train "${FRAMES_PER_TRAIN_SEED}" "${TRAIN_SEEDS[@]}"
    record_split_runs val "${FRAMES_PER_VAL_SEED}" "${VAL_SEEDS[@]}"
    record_split_runs test "${FRAMES_PER_TEST_SEED}" "${TEST_SEEDS[@]}"
    aggregate_split train "${TRAIN_SEEDS[@]}"
    aggregate_split val "${VAL_SEEDS[@]}"
    aggregate_split test "${TEST_SEEDS[@]}"
    extract_split train
    extract_split val
    extract_split test
    ;;
  record)
    record_split_runs train "${FRAMES_PER_TRAIN_SEED}" "${TRAIN_SEEDS[@]}"
    record_split_runs val "${FRAMES_PER_VAL_SEED}" "${VAL_SEEDS[@]}"
    record_split_runs test "${FRAMES_PER_TEST_SEED}" "${TEST_SEEDS[@]}"
    ;;
  aggregate)
    aggregate_split train "${TRAIN_SEEDS[@]}"
    aggregate_split val "${VAL_SEEDS[@]}"
    aggregate_split test "${TEST_SEEDS[@]}"
    ;;
  extract)
    extract_split train
    extract_split val
    extract_split test
    ;;
  train-val)
    record_split_runs train "${FRAMES_PER_TRAIN_SEED}" "${TRAIN_SEEDS[@]}"
    record_split_runs val "${FRAMES_PER_VAL_SEED}" "${VAL_SEEDS[@]}"
    aggregate_split train "${TRAIN_SEEDS[@]}"
    aggregate_split val "${VAL_SEEDS[@]}"
    extract_split train
    extract_split val
    ;;
  *)
    echo "Unsupported MODE=${MODE}" >&2
    echo "Use MODE=all|record|aggregate|extract|train-val" >&2
    exit 2
    ;;
esac

show_summary
echo "[real-depth-suite-v1] done. suite_root=${SUITE_ROOT}"

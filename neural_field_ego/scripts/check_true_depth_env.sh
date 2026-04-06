#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCAL_SENSING_BIN="${WORKSPACE_ROOT}/install/local_sensing/lib/local_sensing/pcl_render_node"

echo "[true-depth-check] workspace=${WORKSPACE_ROOT}"

echo
echo "[true-depth-check] GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
else
  echo "nvidia-smi: missing"
fi

echo
echo "[true-depth-check] CUDA toolkit"
if command -v nvcc >/dev/null 2>&1; then
  which nvcc
  nvcc --version | tail -n 1
elif [ -x /usr/local/cuda/bin/nvcc ]; then
  echo "/usr/local/cuda/bin/nvcc"
  /usr/local/cuda/bin/nvcc --version | tail -n 1
else
  echo "nvcc: missing"
fi

echo
echo "[true-depth-check] local_sensing executables"
if [ -d "${WORKSPACE_ROOT}/install/local_sensing/lib/local_sensing" ]; then
  ls -1 "${WORKSPACE_ROOT}/install/local_sensing/lib/local_sensing"
else
  echo "install/local_sensing/lib/local_sensing not found"
fi

echo
echo "[true-depth-check] pcl_render_node publisher symbols"
if [ -x "${LOCAL_SENSING_BIN}" ]; then
  if strings "${LOCAL_SENSING_BIN}" | rg -n "camera_pose|colordepth" >/tmp/true_depth_strings_check.$$; then
    cat /tmp/true_depth_strings_check.$$
    echo "[true-depth-check] depth-renderer publisher symbols found"
  else
    echo "depth-renderer publisher symbols not found in ${LOCAL_SENSING_BIN}"
  fi
  rm -f /tmp/true_depth_strings_check.$$
else
  echo "${LOCAL_SENSING_BIN} missing or not executable"
fi

echo
echo "[true-depth-check] recommended rebuild"
cat <<'EOF'
cd /home/wxm/ego-planner-swarm
source /opt/ros/humble/setup.bash
colcon build \
  --packages-select local_sensing ego_planner learning_frontend \
  --cmake-clean-cache \
  --cmake-args \
    -DENABLE_CUDA=ON \
    -DLOCAL_SENSING_CUDA_ARCH=86
EOF

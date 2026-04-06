# True Depth CUDA Setup

This project's strict `real_depth_suite` recording path requires a real depth publisher from `local_sensing/pcl_render_node`.

That renderer is a CUDA/C++ build artifact. It does not come from the Python or Conda environment.

## Install Location

Install CUDA in the host Ubuntu system, not inside the `sdf` Conda environment.

Use the Python environment only for:
- label extraction
- training
- evaluation

Use the host system for:
- NVIDIA driver
- CUDA toolkit
- `nvcc`
- ROS 2 / CMake build of `local_sensing`

## Current Machine

Observed on this machine:
- Ubuntu `22.04.5 LTS`
- ROS `humble`
- GPU visible from host: `NVIDIA GeForce RTX 3060 Laptop GPU`
- `nvcc` currently missing

For an RTX 3060, use CUDA arch `86` unless you have a reason to override it.

## Official References

- NVIDIA CUDA Installation Guide for Linux: <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/>
- NVIDIA note on GeForce RTX 30 series CUDA support: <https://developer.nvidia.com/blog/cuda-11-1-introduces-support-rtx-30-series/>

## Host Setup Steps

1. Verify the driver works on the host:

```bash
nvidia-smi
```

2. Install a CUDA toolkit on Ubuntu 22.04 so `nvcc` is available.

Recommended:
- follow the NVIDIA Linux installation guide for Ubuntu 22.04

Minimum acceptance criterion:
- `nvcc --version` works in a fresh shell

3. Re-open the shell and verify:

```bash
which nvcc
nvcc --version
```

4. Rebuild the true depth renderer with CUDA enabled:

```bash
cd /home/wxm/ego-planner-swarm
source /opt/ros/humble/setup.bash
colcon build \
  --packages-select local_sensing ego_planner learning_frontend \
  --cmake-clean-cache \
  --cmake-args \
    -DENABLE_CUDA=ON \
    -DLOCAL_SENSING_CUDA_ARCH=86
```

5. Confirm the installed binary exposes depth-renderer publishers:

```bash
strings /home/wxm/ego-planner-swarm/install/local_sensing/lib/local_sensing/pcl_render_node \
  | rg "camera_pose|colordepth|depth"
```

The output should include at least:
- `camera_pose`
- `colordepth`
- `depth`

6. Run the strict pilot preflight:

```bash
cd /home/wxm/ego-planner-swarm
MODE=test-only TEST_SEED=101 TEST_MAX_FRAMES=2 RECORD_TIMEOUT_SEC=20 \
  neural_field_ego/scripts/run_real_depth_pilot.sh /tmp/real_depth_suite_pilot
```

7. If preflight passes, verify the live topic exists during launch:

```bash
source /opt/ros/humble/setup.bash
source /home/wxm/ego-planner-swarm/install/setup.bash
ros2 topic info -v /drone_0_pcl_render_node/depth
```

Expected:
- publisher count > 0

## Notes

- Do not use `pointcloud_render_node` for official replacement-model training data.
- Do not use cloud-projected pseudo depth as a substitute for this path.
- If `colcon` still behaves like the old fallback build, delete `build/local_sensing` and `install/local_sensing` and rebuild.

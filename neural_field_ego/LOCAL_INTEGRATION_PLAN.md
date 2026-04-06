# Local Integration Plan

## Local Resource Audit

### `ego-planner-swarm`

- `src/uav_simulator/local_sensing/src/pcl_render_node.cpp`
  - already produces depth images and body-related geometric observations
- `src/planner/plan_env/include/plan_env/grid_map.h`
  - current obstacle representation is inflated occupancy, not a differentiable field
- `src/planner/bspline_opt/src/bspline_optimizer.cpp`
  - current rebound distance cost uses precomputed collision directions and clearance penalties

### `sdf-nmpc`

- `sdf_nmpc/network/neural_df.py`
  - useful reference for latent-conditioned distance querying
- `sdf_nmpc/utils/embeddings.py`
  - useful Fourier/off-axis positional encoding reference
- `sdf_nmpc/utils/pos_sampler.py`
  - useful near-surface and free-space sampling patterns
- `sdf_nmpc/utils/losses.py`
  - useful regression, gradient, and eikonal training ideas

### Docker

- `../unified_autonomy_stack/Dockerfile.cuda_pytorch`
  - suitable base image for offline CNDF training
- `../unified_autonomy_stack/Dockerfile.ros2_cuda`
  - suitable future bridge image when ROS topics are needed
- `../unified_autonomy_stack/Dockerfile.ros2_nmpc`
  - reference for a full control-oriented neural runtime

## Integration Decision

For the single-machine first phase, the safest structure is:

1. keep the current ROS2/C++ planner untouched
2. add `neural_field_ego/` as a standalone Python research package
3. train and validate the conditional neural distance field offline
4. use the planner adapter here to emulate the obstacle-cost contract expected by a future optimizer hook

## Phase Plan

### Phase 1: Offline CNDF

- generate or convert offline samples into `obs + query_points + target_distance (+ target_grad)`
- train a neural field with autograd query gradients
- evaluate distance and gradient quality offline
- validate planner-side obstacle penalties using the adapter

### Phase 2: EGO Bridge

- record local depth/range observations from `local_sensing`
- build a lightweight latent encoder runtime next to the planner
- replace occupancy-derived distance surrogates with neural clearance queries inside the obstacle cost path
- keep A* initialization and B-spline machinery unchanged

### Phase 3: Runtime Hardening

- move from Python-only inference to TorchScript or another deployment path
- benchmark latency against planner cycle time
- add guardrails and a fallback occupancy mode

## What We Should Not Do Yet

- rewrite `GridMap`
- remove occupancy inflation from the existing planner
- add ROS topics or C++ bindings before offline metrics are stable
- mix trajectory prediction into the field-learning codepath


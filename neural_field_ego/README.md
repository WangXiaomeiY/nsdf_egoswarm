# Neural Field EGO

`neural_field_ego` is a minimal research codebase for a conditional neural distance field used by a local planner or optimizer.

It is explicitly **not**:

- waypoint prediction
- trajectory generation
- policy learning
- multi-task planning
- ROS or C++ deployment code

The core task is only:

- `obs + body-frame query points -> truncated clearance + autograd gradients`

## Why This Lives Beside EGO-Swarm

The existing `ego-planner-swarm` workspace already provides:

- depth rendering in `src/uav_simulator/local_sensing`
- online occupancy fusion in `src/planner/plan_env`
- B-spline trajectory optimization in `src/planner/bspline_opt`

This subproject stays Python-only so we can first validate the neural field offline, then attach it to the planner later through the planner adapter interface.

## Data Format

Each sample is stored as `.pt` or `.npz` and contains:

- `obs`: `[1, H, W]`
- `query_points`: `[N, 3]`
- `target_distance`: `[N, 1]`
- `target_grad`: `[N, 3]`
- `target_support`: `[N, 1]`
- `known_mask`: `[N, 1]`
- `has_target_grad`: `[N, 1]`
- `valid_mask`: `[N, 1]`

All query points are in body frame.

## Quick Start

Build a toy dataset:

```bash
python scripts/build_dataset.py --config configs/train.yaml --output-root data/toy
```

Train for one run:

```bash
python -m src.train.train_field --config configs/train.yaml
```

Train the replacement-oriented stack from scratch on a strict real-depth suite:

```bash
chmod +x scripts/build_replacement_dataset.sh
chmod +x scripts/train_replacement_stack.sh
python3 scripts/validate_real_data_manifest.py data/real_depth_suite/train_raw/manifest.json data/real_depth_suite/val_raw/manifest.json
./scripts/build_replacement_dataset.sh
./scripts/train_replacement_stack.sh
```

This runs:

- `scripts/validate_real_data_manifest.py`: rejects recordings unless they are fully depth-backed (`require_depth=true`, `require_plan_success=true`, and `saved_with_depth == saved_frames`)
- `scripts/build_replacement_dataset.sh`: regenerates `real_depth_suite/train_samples_replacement` / `val_samples_replacement`
- `configs/train_replacement_vae_real.yaml`: range-image VAE pretraining on strict real-depth samples
- `configs/train_replacement_field_real.yaml`: CNDF training with the pretrained encoder, support supervision, and staged encoder unfreezing

The official recording and sample contract is documented in:

- `../docs/real_depth_dataset_spec.md`

Build a mixed-replay dataset that keeps the original real-depth distribution
while replaying planner hard cases:

```bash
chmod +x scripts/build_mixed_replay_dataset.sh
./scripts/build_mixed_replay_dataset.sh
python -m src.train.train_field --config configs/train_real_depth_v1_mixed_replay.yaml
```

Record a small strict real-depth pilot suite with explicit `train/val/test`
splits:

```bash
chmod +x scripts/run_real_depth_pilot.sh
./scripts/run_real_depth_pilot.sh
```

Check whether the host is ready for the true depth renderer:

```bash
chmod +x scripts/check_true_depth_env.sh
./scripts/check_true_depth_env.sh
```

Host-side CUDA setup for strict real-depth recording is documented in:

- `../docs/true_depth_cuda_setup.md`

Run offline evaluation:

```bash
python -m src.eval.eval_offline --config configs/eval.yaml
```

Run the planner adapter demo:

```bash
python -m src.eval.eval_planner_adapter --config configs/eval.yaml
```

## Docker And Local Reuse

The local machine already contains useful references:

- `../sdf-nmpc`: neural distance field, positional encoding, sampling, losses
- `../unified_autonomy_stack/Dockerfile.cuda_pytorch`: CUDA + PyTorch base
- `../unified_autonomy_stack/Dockerfile.ros2_nmpc`: ROS2 + PyTorch + control stack

This subproject intentionally stays lighter than those images. For the offline workflow, `torch + pyyaml + matplotlib` is enough.

## Intentionally Not Included

- waypoint or trajectory heads
- ROS integration
- C++ planner integration
- real-time deployment
- end-to-end planning
- full signed inside/outside consistency

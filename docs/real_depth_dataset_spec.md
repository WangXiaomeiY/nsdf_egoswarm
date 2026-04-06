# Real-Depth Dataset Specification

## Purpose

This document defines the official data contract for the neural-primary
replacement effort.

The dataset exists to support one objective only:

- replace EGO-Planner's grid-map-based local obstacle query path with a neural
  obstacle oracle

This is not a generic perception benchmark, not a guidance distillation set,
and not a toy reconstruction dataset.

## Hard Principles

The official dataset must obey all of the following rules:

- Only depth-backed recordings are allowed as training or evaluation data.
- Cloud-projected pseudo depth is forbidden as official observation input.
- Toy, smoke, analytic, or synthetic-only datasets are forbidden as official
  training data.
- Classic planner outputs are not training targets for the main model.
- Grid map may remain available only for shadow evaluation, not as the target
  definition for the learned obstacle oracle.

## Scope

This specification covers two layers:

1. raw recordings captured from the simulator with real saved depth frames
2. replacement samples extracted from those recordings for CNDF training

The raw layer must preserve enough information to regenerate labels if the
field definition changes later, for example from truncated unsigned clearance to
truncated narrow-band signed distance.

## Official Directory Layout

The official dataset root is:

- `neural_field_ego/data/real_depth_suite`

Recommended split layout:

- `train_raw`
- `val_raw`
- `test_raw`
- `train_samples_replacement`
- `val_samples_replacement`
- `test_samples_replacement`

Each raw split contains:

- `manifest.json`
- `raw/frame_XXXXX.npz`

Each extracted split contains:

- `metadata.json`
- `sample_XXXXX.pt`

## Raw Recording Contract

### Required recorder settings

The recorder must be launched with:

- `record_require_depth:=true`
- `record_require_plan_success:=true`

Recommended defaults for the first official suite:

- `record_max_frames >= 150` per run
- `record_save_every_n_frames = 1` or `2`
- `image_height = 64`
- `image_width = 256`

### Required raw fields per frame

Every saved `frame_XXXXX.npz` must contain:

- `obs`
- `has_depth`
- `timestamp_ns`
- `odom_position_world`
- `odom_quaternion_wxyz`
- `odom_linear_velocity_body`
- `camera_position_world`
- `camera_quaternion_wxyz`
- `cloud_world`
- `reference_path_world`
- `optimizer_query_path_world`

Optional audit-only fields may also be stored, for example:

- `classic_field_samples_world`

Those audit fields are allowed for visualization and shadow evaluation only.
They must not define the main supervision target.

### Manifest validity rules

An official raw split is valid only if all of the following hold:

- `require_depth == true`
- `require_plan_success == true`
- `saved_frames > 0`
- `saved_with_depth > 0`
- `saved_with_depth == saved_frames`
- `raw_dir` exists on disk

Runs that fail any rule above must be rejected.

## What Counts As "True Data"

For this project, "true data" means:

- the observation tensor fed to the model comes from a recorded depth or range
  image saved by the simulator at collection time
- the recording was accepted only when that frame had valid depth

The following are not valid official observation sources:

- back-projecting `cloud_world` to fabricate `obs`
- analytic toy scenes
- smoke-test scenes used only for code verification
- legacy runs with `require_depth=false`

`cloud_world` is still allowed in raw files for geometric label generation and
offline auditing. The strict rule applies to model input, not to label-side
geometry storage.

## Split Policy

Splits must be separated by run and scene seed, not by adjacent frames from the
same run.

Required policy:

- no train/val/test split may reuse the same recording run
- val and test seeds must be unseen during training
- do not randomly shuffle frames from one run across splits

Recommended first official suite:

- train: 6 to 10 scene seeds
- val: 2 unseen scene seeds
- test: 2 unseen scene seeds

Recommended minimum size before claiming official training:

- train: at least 1000 saved depth-backed frames
- val: at least 200 saved depth-backed frames
- test: at least 200 saved depth-backed frames

Smaller pilot suites are acceptable only for engineering smoke checks and must
be labeled as pilot data, not as the official experiment dataset.

## Scene Coverage Requirements

The official suite should cover the planner's real operating regime:

- straight corridor progress
- mild turns
- narrow passages
- near-obstacle launch or early avoidance
- moderate clutter density changes
- different map seeds

Avoid over-collecting only easy long free-space runs. The dataset must include
near-obstacle situations because replacement quality is judged primarily there.

## Extracted Sample Contract

Each extracted `sample_XXXXX.pt` is the planner-facing training unit.

Required fields:

- `obs`
- `query_points`
- `target_distance`
- `target_grad`
- `has_target_grad`
- `valid_mask`
- `target_support`
- `known_mask`

Recommended audit fields:

- `cloud_body`
- `reference_path_world`
- `optimizer_query_path_world`
- `query_path_world`
- `query_path_body`

All query points must be stored in body frame.

## Observation Contract

The observation contract for the replacement model is:

- single-frame depth or range image
- shape `[1, H, W]`
- current standard resolution `64 x 256`

The extracted sample generator must use the saved depth-backed `obs` as model
input. It must not replace missing depth with cloud projection for official
dataset generation.

## Query Sampling Contract

The extracted sample generator must sample query points for the planner's real
query distribution, not only for generic frustum coverage.

The first official extraction recipe should include:

- planner corridor samples around `optimizer_query_path_world` or fallback
  `reference_path_world`
- near-surface samples near observed geometry
- free-space samples along valid rays
- random volume samples inside the local body-frame volume

The current working configuration is:

- `num_query_points = 2048`
- `corridor_ratio = 0.35`
- `near_surface_ratio = 0.4`
- `free_space_ratio = 0.25`
- `random_volume_ratio = 0.2`

The corridor-heavy bias is intentional because the goal is planner replacement,
not generic field regression across the whole frustum.

## Label Contract

### Distance and gradient

`target_distance` and `target_grad` must be geometric labels derived from the
recorded scene geometry, not from classic planner guidance.

Current requirement:

- no classic gradient override
- no classic obstacle cost distillation as the main label source

The raw suite must preserve enough geometry to regenerate labels if we later
switch from truncated unsigned clearance to truncated narrow-band signed
distance. The raw recordings therefore matter more than any one extracted label
format revision.

### Support and known-mask

`known_mask` answers:

- does the current ray have a valid observation at all?

`target_support` answers:

- is this query point supported by the current observation rather than hidden
  behind an observed surface?

Current v1 rule:

- `known_mask = in_fov AND valid_depth_at_projected_pixel`
- `target_support = known_mask AND point_range <= observed_range + support_margin`

Current working defaults:

- `support_margin = 0.10 m`
- `min_valid_range = 1e-3`

These labels are planner-facing safety signals. They are needed so
neural-primary can decide between "trust the field" and "hover".

## Rejection Rules

The following data must be rejected from official training:

- any manifest with `require_depth=false`
- any manifest with `require_plan_success=false`
- any manifest with `saved_with_depth != saved_frames`
- any run whose `raw_dir` is missing or incomplete
- any extracted dataset built from cloud-projected pseudo depth
- any mixed suite that combines pilot, toy, or legacy cloud-backed runs with
  official real-depth runs

## Recording Workflow

For a single run:

```bash
cd /home/wxm/ego-planner-swarm
src/planner/learning_frontend/scripts/run_depth_data_pipeline.sh \
  /tmp/lf_dataset run_seed_101 \
  /home/wxm/ego-planner-swarm/neural_field_ego/data/real_depth_suite/train_samples_replacement
```

For train and val splits recorded through the current helper pipeline:

```bash
cd /home/wxm/ego-planner-swarm
MODE=all \
TRAIN_SEED=101 \
VAL_SEED=201 \
src/planner/learning_frontend/scripts/run_planner_grad_data_pipeline.sh \
  /home/wxm/ego-planner-swarm/neural_field_ego/data/real_depth_suite
```

For official use, every recorded manifest must pass:

```bash
cd /home/wxm/ego-planner-swarm
python3 neural_field_ego/scripts/validate_real_data_manifest.py \
  neural_field_ego/data/real_depth_suite/train_raw/manifest.json \
  neural_field_ego/data/real_depth_suite/val_raw/manifest.json
```

If a manifest fails, the split is invalid and must be re-recorded.

## What This Dataset Is For

Once the data contract is satisfied, the next steps are:

1. choose the final perception architecture
2. train the perception stack from scratch on `real_depth_suite`
3. attach the resulting model to `neural-primary + hover`
4. evaluate replacement, not assistance

This sequencing is deliberate. The data contract comes first so that later
model choices do not bend the task definition.

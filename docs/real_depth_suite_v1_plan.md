# Real-Depth Suite V1 Plan

## Goal

Record the first official true-depth dataset for neural-primary replacement.

This is the first dataset version intended for real training, not a pilot
smoke-check set.

## Recommended Size

- train: 8 scene seeds x 150 saved frames = 1200 frames
- val: 2 unseen scene seeds x 150 saved frames = 300 frames
- test: 2 unseen scene seeds x 150 saved frames = 300 frames

Total official v1 size:

- 1800 depth-backed frames

This comfortably exceeds the minimum official recommendation from
[real_depth_dataset_spec.md](/home/wxm/ego-planner-swarm/docs/real_depth_dataset_spec.md)
while keeping recording time manageable.

## Seed Split

Suggested split for v1:

- train seeds: `101 102 103 104 105 106 107 108`
- val seeds: `201 202`
- test seeds: `301 302`

Policy:

- val/test seeds must remain unseen during training
- split assignment is by run seed, never by random frame shuffle

## Recording Defaults

- `record_require_depth:=true`
- `record_require_plan_success:=true`
- `record_save_every_n_frames:=1`
- `local_sensing_executable:=pcl_render_node`
- `frames_per_seed:=150`

Recommended timeout per run:

- `240s` to leave enough room for planner startup and safe recording

## Directory Layout

Recommended official v1 root:

- `neural_field_ego/data/real_depth_suite_v1`

Inside the suite root:

- `_runs/train/train_s101/...`
- `_runs/train/train_s102/...`
- `_runs/...`
- `train_raw/manifest.json`
- `train_raw/raw/frame_XXXXX.npz`
- `val_raw/manifest.json`
- `val_raw/raw/frame_XXXXX.npz`
- `test_raw/manifest.json`
- `test_raw/raw/frame_XXXXX.npz`
- `train_samples_replacement/`
- `val_samples_replacement/`
- `test_samples_replacement/`

The `_runs/` folders are audit runs kept for traceability. The official
training/eval inputs are the aggregated split folders.

## Workflow

1. Record each seed as an independent strict run.
2. Validate every per-run `manifest.json`.
3. Aggregate runs into split-level official raw folders.
4. Validate the aggregated split manifests.
5. Extract replacement samples for train/val/test.
6. Start official two-stage training.

## Entry Script

Use:

- [run_real_depth_suite_v1.sh](/home/wxm/ego-planner-swarm/neural_field_ego/scripts/run_real_depth_suite_v1.sh)

It records all split seeds, aggregates them into the official split layout, and
extracts replacement samples.

# Neural-Primary Replacement Roadmap

## Objective

Replace EGO-Planner's grid-map-based local obstacle query path with a neural
distance field. The neural field becomes the primary local obstacle oracle.
Grid-map obstacle querying is removed from the main local planning loop. Unsafe
or low-confidence cases fall back to hover / emergency stop instead of classic
local obstacle cost.

## Phase 1: Data And Label Contract

Goal:
- Remove classic-guidance supervision from the training target.
- Add planner-facing supervision fields that later support neural-primary mode.

Code touch points:
- `src/planner/learning_frontend/scripts/extract_labels.py`
- `neural_field_ego/src/utils/geometry.py`
- `neural_field_ego/src/datasets/field_dataset.py`
- `neural_field_ego/src/losses/field_losses.py`

Deliverables:
- Pure geometric `target_distance`
- Pure geometric `target_grad`
- `target_support`
- `known_mask`
- Backward-compatible dataset loading for old samples

Acceptance:
- New samples can be generated without classic gradient override.
- New samples contain support / known fields.
- Training code can read both old and new samples.

## Phase 2: Perception Training Stack

Goal:
- Rebuild the perception stack around a `VAE/encoder + conditional DF query net`
  design inspired by `sdf-nmpc`, but trained for planner replacement rather
  than generic NMPC field prediction.

Code touch points:
- `neural_field_ego/src/models/encoder.py`
- `neural_field_ego/src/models/query_mlp.py`
- `neural_field_ego/src/models/neural_field.py`
- `neural_field_ego/src/train/train_field.py`
- `neural_field_ego/src/train/validate_field.py`
- new `neural_field_ego/src/train/train_vae.py`
- training configs under `neural_field_ego/configs/`

Deliverables:
- Deterministic latent encoder for inference
- Conditional DF model that predicts at least `distance/clearance`
- Added `support` prediction head
- Losses for distance, gradient, support, eikonal

Acceptance:
- Offline near-obstacle MAE improves over current baseline.
- Support classification is calibrated enough to drive hover decisions.

## Phase 3: Neural Obstacle Oracle Service

Goal:
- Upgrade the online monitor from "guidance publisher" to "planner obstacle
  oracle".

Code touch points:
- `src/planner/learning_frontend/srv/BatchDistanceFieldQuery.srv`
- `src/planner/learning_frontend/scripts/neural_cost_monitor`

Deliverables:
- Service returns `distance`, `gradient`, `support`, latency, observation source
- Published samples become visualization / debugging only

Acceptance:
- Online batch queries expose all planner-facing quantities.
- Timeout and low-support cases are detectable from the service response.

## Phase 4: Bspline Optimizer Replacement

Goal:
- Replace the main local obstacle term with neural-field-derived obstacle
  constraints.

Code touch points:
- `src/planner/bspline_opt/include/bspline_opt/bspline_optimizer.h`
- `src/planner/bspline_opt/src/bspline_optimizer.cpp`
- `src/planner/plan_manage/src/planner_manager.cpp`

Deliverables:
- Neural obstacle sample / constraint structure
- Neural-primary obstacle cost
- Removal of classic obstacle-cost retry logic from the main path

Acceptance:
- `combineCostRebound()` no longer treats classic obstacle cost as the default
  local obstacle source.
- Rebound / collision refresh can be driven by neural queries.

## Phase 5: Hover Safety Policy

Goal:
- Replace classic local obstacle fallback with hover / emergency stop.

Code touch points:
- `src/planner/plan_manage/include/ego_planner/ego_replan_fsm.h`
- `src/planner/plan_manage/src/ego_replan_fsm.cpp`
- `src/planner/plan_manage/src/planner_manager.cpp`

Deliverables:
- Low-support, timeout, and near-collision thresholds
- Replan-once then hover policy
- Removal of "retry with classical obstacle cost only"

Acceptance:
- Unsafe or unsupported neural cases enter `EMERGENCY_STOP` / hover.
- Grid-map local obstacle query is not used as planner-side fallback.

## Phase 6: Replacement Experiments

Goal:
- Validate replacement, not assistance.

Required variants:
- `classic-only`
- `neural-primary + hover`
- `neural-only toy / controlled`

Required metrics:
- planning success rate
- collision rate
- hover trigger rate
- low-support trigger rate
- neural query latency
- near-obstacle reliability

## Execution Order

1. Complete Phase 1 first.
2. Start Phase 2 once the new label contract is stable.
3. Do not spend more time tuning classic-guidance weights.
4. Move to Phase 3 and Phase 4 only after the new field outputs are stable.
5. Keep all evaluation framed as "replacement evidence".

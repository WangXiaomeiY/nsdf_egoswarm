# EGO-Planner-Swarm Minimal

This repository is a GitHub-ready minimal workspace for the neural-field-for-EGO-planner effort.

It keeps:

- ROS2/C++ planner integration under `src/`
- the Python neural field project under `neural_field_ego/`
- project notes under `docs/`

It intentionally does not keep:

- `build/`, `install/`, `log/`
- recorded datasets
- checkpoints, visualizations, and evaluation outputs
- Python cache files and editor-local state

## Repository Layout

```text
.
├── docs/                project notes and dataset specs
├── neural_field_ego/    training, evaluation, configs, scripts, tests
└── src/                 ROS2 planner and simulator code
```

## Local Workflow

Build the ROS2 packages locally:

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select ego_planner learning_frontend
```

Run neural-field training and evaluation from the Python subproject:

```bash
cd neural_field_ego
python -m src.train.train_field --config configs/train.yaml
python -m src.eval.eval_offline --config configs/eval.yaml
```

Dataset recordings and training outputs are expected to live under:

- `neural_field_ego/data/`
- `neural_field_ego/outputs/`

Those directories are kept out of Git on purpose.

## Upload Notes

- Review `git status` before pushing because the planner source tree already contains local code changes.
- If you want a public-facing repo, add a license and trim any internal-only docs before publishing.

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models.neural_field import build_model_from_config
from src.planner_adapter.obstacle_cost import (
    AnalyticSphereFieldProvider,
    ModelDistanceFieldProvider,
    ObstacleCostAdapter,
)
from src.utils.geometry import LocalVolume, analytic_sphere_range_image
from src.utils.io import ensure_dir, load_checkpoint, load_yaml, resolve_device, save_json, set_seed
from src.utils.vis import plot_distance_heatmap, plot_gradient_vector_field, plot_trajectory_distance_curve


def _build_demo_provider(
    config: dict[str, Any],
    checkpoint_path: str | None,
    sample_path: str | None,
    device: torch.device,
):
    data_cfg = config["data"]
    hfov_rad = math.radians(float(data_cfg["hfov_deg"]))
    vfov_rad = math.radians(float(data_cfg["vfov_deg"]))
    d_max = float(data_cfg["d_max"])

    if checkpoint_path is None:
        centers = torch.tensor([[2.0, 0.35, 0.0]], dtype=torch.float32, device=device)
        radii = torch.tensor([0.45], dtype=torch.float32, device=device)
        obs = analytic_sphere_range_image(
            centers,
            radii,
            height=int(data_cfg["image_height"]),
            width=int(data_cfg["image_width"]),
            hfov_rad=hfov_rad,
            vfov_rad=vfov_rad,
            d_max=d_max,
            device=device,
        ).unsqueeze(0)
        return AnalyticSphereFieldProvider(centers, radii, d_max), obs, centers

    if sample_path is None:
        raise ValueError("A sample file is required when running the planner demo with a learned checkpoint.")
    sample = torch.load(sample_path, map_location=device)
    obs = sample["obs"].to(device)
    if obs.ndim == 3:
        obs = obs.unsqueeze(0)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = build_model_from_config(checkpoint.get("config", config)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return ModelDistanceFieldProvider(model), obs, None


def run_planner_demo(
    config: dict[str, Any],
    checkpoint_path: str | None = None,
    sample_path: str | None = None,
) -> dict[str, float]:
    """Run a toy optimization loop that pushes a trajectory away from obstacles."""

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device"))
    output_dir = ensure_dir(config["output_dir"])
    provider, obs, obstacle_centers = _build_demo_provider(config, checkpoint_path, sample_path, device)

    adapter = ObstacleCostAdapter(provider, safe_margin=float(config["eval"]["safe_margin"]))
    steps = int(config["eval"]["planner_demo_steps"])
    step_size = float(config["eval"]["planner_demo_step_size"])

    num_points = 25
    traj = torch.zeros(1, num_points, 3, dtype=torch.float32, device=device)
    traj[0, :, 0] = torch.linspace(0.2, 3.8, num_points, device=device)
    traj[0, :, 1] = 0.0
    traj[0, :, 2] = 0.0
    traj_initial = traj.clone()

    initial_result = adapter.evaluate(obs, traj)
    for _ in range(steps):
        result = adapter.evaluate(obs, traj)
        step_grad = result.pointwise_gradients.clone()
        step_grad[:, 0, :] = 0.0
        step_grad[:, -1, :] = 0.0
        traj = traj - step_size * step_grad

    final_result = adapter.evaluate(obs, traj)

    volume = LocalVolume()
    xs = torch.linspace(volume.x[0], volume.x[1], 80, device=device)
    ys = torch.linspace(volume.y[0], volume.y[1], 80, device=device)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    grid_points = torch.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), torch.zeros_like(grid_x).reshape(-1)],
        dim=-1,
    ).unsqueeze(0)
    with torch.enable_grad():
        grid_dist, grid_grad, _grid_support = provider.query_distance_grad_support(obs, grid_points)

    plot_distance_heatmap(
        x_coords=xs.cpu().numpy(),
        y_coords=ys.cpu().numpy(),
        values=grid_dist.reshape(xs.shape[0], ys.shape[0]).detach().cpu().numpy().T,
        output_path=output_dir / "planner_distance_heatmap.png",
        title="CNDF clearance slice",
        trajectories=[
            traj_initial[0, :, :2].detach().cpu().numpy(),
            traj[0, :, :2].detach().cpu().numpy(),
        ],
        obstacle_centers=None if obstacle_centers is None else obstacle_centers[:, :2].detach().cpu().numpy(),
    )
    plot_gradient_vector_field(
        x_coords=xs.cpu().numpy(),
        y_coords=ys.cpu().numpy(),
        grad_x=grid_grad[0, :, 0].reshape(xs.shape[0], ys.shape[0]).detach().cpu().numpy().T,
        grad_y=grid_grad[0, :, 1].reshape(xs.shape[0], ys.shape[0]).detach().cpu().numpy().T,
        output_path=output_dir / "planner_gradient_field.png",
        title="CNDF gradient field slice",
    )
    plot_trajectory_distance_curve(
        distances_before=initial_result.distances[0, :, 0].detach().cpu().numpy(),
        distances_after=final_result.distances[0, :, 0].detach().cpu().numpy(),
        output_path=output_dir / "planner_trajectory_distance_curve.png",
        title="Trajectory clearance before/after optimization",
    )

    metrics = {
        "initial_cost": float(initial_result.cost.detach().item()),
        "final_cost": float(final_result.cost.detach().item()),
        "mean_initial_clearance": float(initial_result.distances.mean().detach().item()),
        "mean_final_clearance": float(final_result.distances.mean().detach().item()),
    }
    save_json(metrics, output_dir / "planner_demo_metrics.json")
    print(metrics)
    return metrics


def main() -> None:
    """CLI entrypoint for the planner adapter demo."""

    parser = argparse.ArgumentParser(description="Run the planner-side obstacle cost demo.")
    parser.add_argument("--config", default="configs/eval.yaml", help="Path to the YAML config file.")
    parser.add_argument("--checkpoint", default=None, help="Optional learned-model checkpoint.")
    parser.add_argument("--sample", default=None, help="Optional sample file for learned-model demo mode.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    checkpoint_path = args.checkpoint or config.get("checkpoint")
    run_planner_demo(config, checkpoint_path=checkpoint_path if Path(str(checkpoint_path)).exists() else None, sample_path=args.sample)


if __name__ == "__main__":
    main()

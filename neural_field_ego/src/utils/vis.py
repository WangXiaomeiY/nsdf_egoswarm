from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def _import_pyplot():
    import matplotlib.pyplot as plt

    return plt


def plot_distance_heatmap(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    values: np.ndarray,
    output_path: str | Path,
    title: str,
    trajectories: Iterable[np.ndarray] | None = None,
    obstacle_centers: np.ndarray | None = None,
) -> None:
    """Save a 2D heatmap of predicted distance values."""

    plt = _import_pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(
        values,
        origin="lower",
        extent=[x_coords.min(), x_coords.max(), y_coords.min(), y_coords.max()],
        aspect="auto",
        cmap="viridis",
    )
    fig.colorbar(image, ax=ax, label="Predicted clearance [m]")

    if trajectories is not None:
        colors = ["white", "tomato", "gold"]
        for idx, trajectory in enumerate(trajectories):
            color = colors[min(idx, len(colors) - 1)]
            ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=2.0)

    if obstacle_centers is not None and obstacle_centers.size > 0:
        ax.scatter(obstacle_centers[:, 0], obstacle_centers[:, 1], c="red", s=30, label="Obstacle center")
        ax.legend(loc="upper right")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def plot_trajectory_distance_curve(
    distances_before: np.ndarray,
    distances_after: np.ndarray,
    output_path: str | Path,
    title: str,
) -> None:
    """Save a distance-along-trajectory curve before and after optimization."""

    plt = _import_pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    idx = np.arange(distances_before.shape[0])
    ax.plot(idx, distances_before, label="before", linewidth=2.0)
    ax.plot(idx, distances_after, label="after", linewidth=2.0)
    ax.set_xlabel("Trajectory point index")
    ax.set_ylabel("Clearance [m]")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def plot_gradient_vector_field(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    output_path: str | Path,
    title: str,
) -> None:
    """Save a 2D gradient vector field plot."""

    plt = _import_pyplot()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.quiver(grid_x, grid_y, grad_x, grad_y, angles="xy", scale_units="xy", scale=1.0)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


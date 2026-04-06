#!/usr/bin/python3

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from nav_msgs.msg import Path as NavPath
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray


def _cloud_to_xyz(msg: PointCloud2) -> np.ndarray:
    return np.asarray(
        [(point[0], point[1], point[2]) for point in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)],
        dtype=np.float32,
    )


def _path_to_xyz(msg: NavPath) -> np.ndarray:
    return np.asarray(
        [(pose.pose.position.x, pose.pose.position.y, pose.pose.position.z) for pose in msg.poses],
        dtype=np.float32,
    )


def _parse_field_samples(msg: Float32MultiArray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if not msg.data:
        return None

    sample_width = 0
    if len(msg.data) % 9 == 0:
        sample_width = 9
    elif len(msg.data) % 8 == 0:
        sample_width = 8
    if sample_width == 0:
        return None

    data = np.asarray(msg.data, dtype=np.float32).reshape(-1, sample_width)
    points = data[:, 0:3]
    gradients = data[:, 3:6]
    clearances = data[:, 6]
    penalties = data[:, 7]
    indices = np.rint(data[:, 8]).astype(np.int32) if sample_width == 9 else np.full((data.shape[0],), -1, dtype=np.int32)
    return points, gradients, clearances, penalties, indices


def _subsample(points: np.ndarray, max_points: int, seed: int = 0) -> np.ndarray:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points
    rng = np.random.default_rng(seed)
    indices = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[indices]


def _compute_xy_occ_ratio(points: np.ndarray, resolution: float = 0.2) -> float:
    if points.shape[0] == 0:
        return 0.0
    xy_bins = np.floor(points[:, :2] / resolution).astype(np.int32)
    unique_xy = np.unique(xy_bins, axis=0)
    min_xy = xy_bins.min(axis=0)
    max_xy = xy_bins.max(axis=0)
    grid_cells = int((max_xy[0] - min_xy[0] + 1) * (max_xy[1] - min_xy[1] + 1))
    return float(len(unique_xy) / grid_cells) if grid_cells > 0 else 0.0


@dataclass
class OverlaySnapshot:
    stamp_sec: float
    path_points: np.ndarray
    sample_points: np.ndarray
    sample_gradients: np.ndarray
    clearances: np.ndarray
    penalties: np.ndarray
    control_point_indices: np.ndarray

    @property
    def score(self) -> tuple[int, float, float]:
        if self.penalties.size == 0:
            return (0, 0.0, 0.0)
        return (
            int(self.penalties.size),
            float(np.max(self.penalties)),
            float(np.sum(self.penalties)),
        )


@dataclass
class ZoomGroup:
    group_id: int
    sample_indices: np.ndarray
    path_indices: np.ndarray
    penalty_sum: float
    penalty_max: float
    clearance_min: float


class NeuralOverlayCapture(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("neural_overlay_capture")
        self.args = args
        self.latest_map = np.zeros((0, 3), dtype=np.float32)
        self.latest_path = np.zeros((0, 3), dtype=np.float32)
        self.best_snapshot: OverlaySnapshot | None = None
        self.sample_message_count = 0

        self.create_subscription(PointCloud2, args.map_topic, self.map_callback, 1)
        self.create_subscription(NavPath, args.path_topic, self.path_callback, 10)
        self.create_subscription(Float32MultiArray, args.sample_topic, self.sample_callback, 10)

    def map_callback(self, msg: PointCloud2) -> None:
        xyz = _cloud_to_xyz(msg)
        if xyz.size != 0:
            self.latest_map = xyz

    def path_callback(self, msg: NavPath) -> None:
        xyz = _path_to_xyz(msg)
        if xyz.shape[0] >= 2:
            self.latest_path = xyz

    def sample_callback(self, msg: Float32MultiArray) -> None:
        parsed = _parse_field_samples(msg)
        self.sample_message_count += 1
        if parsed is None or self.latest_path.shape[0] < 2:
            return

        sample_points, sample_gradients, clearances, penalties, control_point_indices = parsed
        if sample_points.shape[0] < self.args.min_active_points:
            return

        snapshot = OverlaySnapshot(
            stamp_sec=time.time(),
            path_points=self.latest_path.copy(),
            sample_points=sample_points.copy(),
            sample_gradients=sample_gradients.copy(),
            clearances=clearances.copy(),
            penalties=penalties.copy(),
            control_point_indices=control_point_indices.copy(),
        )
        if self.best_snapshot is None or snapshot.score > self.best_snapshot.score:
            self.best_snapshot = snapshot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture a live overlay of map, planner path, and neural active points.")
    parser.add_argument("--map-topic", default="/map_generator/global_cloud")
    parser.add_argument("--path-topic", default="/drone_0_learning/optimizer_query_path")
    parser.add_argument("--sample-topic", default="/drone_0_learning/neural_field_samples")
    parser.add_argument("--output-image", type=Path, required=True)
    parser.add_argument("--output-zoom-image", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--duration-sec", type=float, default=20.0)
    parser.add_argument("--min-active-points", type=int, default=1)
    parser.add_argument("--max-map-points-plot", type=int, default=60000)
    parser.add_argument("--gradient-arrow-scale", type=float, default=0.45)
    parser.add_argument("--zoom-margin-xy", type=float, default=0.9)
    parser.add_argument("--zoom-margin-z", type=float, default=0.35)
    parser.add_argument("--max-zoom-groups", type=int, default=3)
    return parser


def plot_overlay(
    map_points: np.ndarray,
    snapshot: OverlaySnapshot,
    output_image: Path,
    gradient_arrow_scale: float,
    max_map_points_plot: int,
) -> None:
    map_plot = _subsample(map_points, max_map_points_plot)
    penalties = snapshot.penalties
    clearances = snapshot.clearances
    path_points = snapshot.path_points
    active_points = snapshot.sample_points
    gradients = snapshot.sample_gradients

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=180)
    fig.suptitle(
        "Planner Path And Neural Active Points Overlay\n"
        f"path_points={path_points.shape[0]} active_points={active_points.shape[0]} "
        f"max_penalty={float(np.max(penalties)):.4f}",
        fontsize=13,
    )

    top = axes[0]
    top.scatter(map_plot[:, 0], map_plot[:, 1], s=0.35, c="#d0d0d0", alpha=0.22, linewidths=0, label="map")
    top.plot(path_points[:, 0], path_points[:, 1], color="#1f77b4", linewidth=2.0, label="optimizer path")
    top.scatter(path_points[0, 0], path_points[0, 1], c="#2ca02c", s=34, marker="o", label="path start")
    top.scatter(path_points[-1, 0], path_points[-1, 1], c="#9467bd", s=34, marker="X", label="path end")
    active_scatter = top.scatter(
        active_points[:, 0],
        active_points[:, 1],
        c=penalties,
        s=30.0 + 220.0 * (penalties / max(float(np.max(penalties)), 1.0e-6)),
        cmap="inferno",
        edgecolors="black",
        linewidths=0.35,
        label="neural active points",
    )
    top.quiver(
        active_points[:, 0],
        active_points[:, 1],
        gradients[:, 0],
        gradients[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0 / max(gradient_arrow_scale, 1.0e-6),
        color="#ff7f0e",
        width=0.004,
        alpha=0.9,
        label="clearance gradient",
    )
    top.set_title("Top View (x-y)")
    top.set_xlabel("x [m]")
    top.set_ylabel("y [m]")
    top.set_aspect("equal", adjustable="box")
    top.grid(True, alpha=0.2)
    top.legend(loc="upper right", fontsize=8)

    side = axes[1]
    side.scatter(map_plot[:, 0], map_plot[:, 2], s=0.35, c="#d0d0d0", alpha=0.22, linewidths=0)
    side.plot(path_points[:, 0], path_points[:, 2], color="#1f77b4", linewidth=2.0)
    side.scatter(
        active_points[:, 0],
        active_points[:, 2],
        c=clearances,
        s=30.0 + 220.0 * (penalties / max(float(np.max(penalties)), 1.0e-6)),
        cmap="viridis_r",
        edgecolors="black",
        linewidths=0.35,
    )
    side.quiver(
        active_points[:, 0],
        active_points[:, 2],
        gradients[:, 0],
        gradients[:, 2],
        angles="xy",
        scale_units="xy",
        scale=1.0 / max(gradient_arrow_scale, 1.0e-6),
        color="#ff7f0e",
        width=0.004,
        alpha=0.9,
    )
    side.set_title("Side View (x-z)")
    side.set_xlabel("x [m]")
    side.set_ylabel("z [m]")
    side.grid(True, alpha=0.2)

    penalty_bar = fig.colorbar(active_scatter, ax=top, shrink=0.82, pad=0.02)
    penalty_bar.set_label("penalty")

    clearance_scatter = side.collections[-1]
    clearance_bar = fig.colorbar(clearance_scatter, ax=side, shrink=0.82, pad=0.02)
    clearance_bar.set_label("clearance [m]")

    fig.tight_layout()
    output_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_image, bbox_inches="tight")


def build_zoom_groups(snapshot: OverlaySnapshot, max_groups: int) -> list[ZoomGroup]:
    if snapshot.sample_points.shape[0] == 0 or max_groups <= 0:
        return []

    control_indices = snapshot.control_point_indices.copy()
    if np.any(control_indices >= 0):
        proxy_indices = control_indices.copy()
        invalid_mask = proxy_indices < 0
        if np.any(invalid_mask):
            proxy_indices[invalid_mask] = np.arange(np.count_nonzero(invalid_mask), dtype=np.int32)
    else:
        path_points = snapshot.path_points
        diff = snapshot.sample_points[:, None, :] - path_points[None, :, :]
        proxy_indices = np.argmin(np.linalg.norm(diff, axis=-1), axis=1).astype(np.int32)

    order = np.argsort(proxy_indices)
    sorted_proxy = proxy_indices[order]
    groups: list[np.ndarray] = []
    current_indices = [int(order[0])]
    for idx_in_order in range(1, order.shape[0]):
        previous_proxy = int(sorted_proxy[idx_in_order - 1])
        current_proxy = int(sorted_proxy[idx_in_order])
        current_original = int(order[idx_in_order])
        if current_proxy - previous_proxy > 2:
            groups.append(np.asarray(current_indices, dtype=np.int32))
            current_indices = [current_original]
        else:
            current_indices.append(current_original)
    groups.append(np.asarray(current_indices, dtype=np.int32))

    zoom_groups: list[ZoomGroup] = []
    for group_id, sample_group in enumerate(groups):
        path_indices = proxy_indices[sample_group]
        path_indices = np.unique(np.clip(path_indices, 0, max(snapshot.path_points.shape[0] - 1, 0)))
        if path_indices.size == 0:
            continue
        local_path_indices = np.arange(
            max(0, int(path_indices.min()) - 1),
            min(snapshot.path_points.shape[0], int(path_indices.max()) + 2),
            dtype=np.int32,
        )
        penalties = snapshot.penalties[sample_group]
        clearances = snapshot.clearances[sample_group]
        zoom_groups.append(
            ZoomGroup(
                group_id=group_id,
                sample_indices=sample_group,
                path_indices=local_path_indices,
                penalty_sum=float(np.sum(penalties)),
                penalty_max=float(np.max(penalties)),
                clearance_min=float(np.min(clearances)),
            )
        )

    zoom_groups.sort(key=lambda group: (group.penalty_sum, group.penalty_max, group.sample_indices.size), reverse=True)
    return zoom_groups[:max_groups]


def plot_zoom_overlay(
    map_points: np.ndarray,
    snapshot: OverlaySnapshot,
    zoom_groups: list[ZoomGroup],
    output_image: Path,
    gradient_arrow_scale: float,
    max_map_points_plot: int,
    zoom_margin_xy: float,
    zoom_margin_z: float,
) -> None:
    if not zoom_groups:
        return

    map_plot = _subsample(map_points, max_map_points_plot, seed=7)
    fig, axes = plt.subplots(len(zoom_groups), 2, figsize=(12, 4.6 * len(zoom_groups)), dpi=180)
    if len(zoom_groups) == 1:
        axes = np.asarray([axes])

    fig.suptitle("Neural Active Regions Local Zoom", fontsize=14)
    for row, group in enumerate(zoom_groups):
        sample_points = snapshot.sample_points[group.sample_indices]
        sample_gradients = snapshot.sample_gradients[group.sample_indices]
        penalties = snapshot.penalties[group.sample_indices]
        clearances = snapshot.clearances[group.sample_indices]
        path_points = snapshot.path_points[group.path_indices]

        combined_xy = np.vstack([sample_points[:, :2], path_points[:, :2]])
        x_min = float(np.min(combined_xy[:, 0]) - zoom_margin_xy)
        x_max = float(np.max(combined_xy[:, 0]) + zoom_margin_xy)
        y_min = float(np.min(combined_xy[:, 1]) - zoom_margin_xy)
        y_max = float(np.max(combined_xy[:, 1]) + zoom_margin_xy)
        z_min = float(np.min(np.vstack([sample_points[:, 2:3], path_points[:, 2:3]])) - zoom_margin_z)
        z_max = float(np.max(np.vstack([sample_points[:, 2:3], path_points[:, 2:3]])) + zoom_margin_z)

        in_xy = (
            (map_plot[:, 0] >= x_min)
            & (map_plot[:, 0] <= x_max)
            & (map_plot[:, 1] >= y_min)
            & (map_plot[:, 1] <= y_max)
        )
        in_xz = (
            (map_plot[:, 0] >= x_min)
            & (map_plot[:, 0] <= x_max)
            & (map_plot[:, 2] >= z_min)
            & (map_plot[:, 2] <= z_max)
        )
        map_xy = map_plot[in_xy]
        map_xz = map_plot[in_xz]

        top = axes[row, 0]
        if map_xy.size != 0:
            top.scatter(map_xy[:, 0], map_xy[:, 1], s=0.6, c="#d6d6d6", alpha=0.35, linewidths=0)
        top.plot(path_points[:, 0], path_points[:, 1], color="#1f77b4", linewidth=2.2)
        top.scatter(
            sample_points[:, 0],
            sample_points[:, 1],
            c=penalties,
            s=50.0 + 260.0 * (penalties / max(float(np.max(penalties)), 1.0e-6)),
            cmap="inferno",
            edgecolors="black",
            linewidths=0.45,
            zorder=3,
        )
        top.quiver(
            sample_points[:, 0],
            sample_points[:, 1],
            sample_gradients[:, 0],
            sample_gradients[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0 / max(gradient_arrow_scale, 1.0e-6),
            color="#ff7f0e",
            width=0.005,
            alpha=0.95,
            zorder=4,
        )
        for local_idx, (point, penalty, clearance) in enumerate(zip(sample_points, penalties, clearances)):
            top.text(
                float(point[0] + 0.05),
                float(point[1] + 0.05),
                f"{local_idx}:{penalty:.03f}",
                fontsize=7,
                color="#4d1d00",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.0},
            )
        top.set_title(
            f"Group {row + 1} Top View | samples={sample_points.shape[0]} "
            f"sum_penalty={group.penalty_sum:.3f}"
        )
        top.set_xlabel("x [m]")
        top.set_ylabel("y [m]")
        top.set_aspect("equal", adjustable="box")
        top.set_xlim(x_min, x_max)
        top.set_ylim(y_min, y_max)
        top.grid(True, alpha=0.2)

        side = axes[row, 1]
        if map_xz.size != 0:
            side.scatter(map_xz[:, 0], map_xz[:, 2], s=0.6, c="#d6d6d6", alpha=0.35, linewidths=0)
        side.plot(path_points[:, 0], path_points[:, 2], color="#1f77b4", linewidth=2.2)
        side.scatter(
            sample_points[:, 0],
            sample_points[:, 2],
            c=clearances,
            s=50.0 + 260.0 * (penalties / max(float(np.max(penalties)), 1.0e-6)),
            cmap="viridis_r",
            edgecolors="black",
            linewidths=0.45,
            zorder=3,
        )
        side.quiver(
            sample_points[:, 0],
            sample_points[:, 2],
            sample_gradients[:, 0],
            sample_gradients[:, 2],
            angles="xy",
            scale_units="xy",
            scale=1.0 / max(gradient_arrow_scale, 1.0e-6),
            color="#ff7f0e",
            width=0.005,
            alpha=0.95,
            zorder=4,
        )
        side.set_title(
            f"Group {row + 1} Side View | min_clearance={group.clearance_min:.3f} m"
        )
        side.set_xlabel("x [m]")
        side.set_ylabel("z [m]")
        side.set_xlim(x_min, x_max)
        side.set_ylim(z_min, z_max)
        side.grid(True, alpha=0.2)

    fig.tight_layout()
    output_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_image, bbox_inches="tight")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    rclpy.init(args=None)
    node = NeuralOverlayCapture(args)
    start_time = time.time()
    try:
        while rclpy.ok() and time.time() - start_time < args.duration_sec:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        map_points = node.latest_map.copy()
        snapshot = node.best_snapshot
        sample_message_count = node.sample_message_count
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if map_points.shape[0] == 0:
        raise RuntimeError("did not receive map points")
    if snapshot is None:
        raise RuntimeError(
            "did not receive a neural active-point snapshot; try increasing --duration-sec or checking neural guidance topics"
        )

    plot_overlay(
        map_points=map_points,
        snapshot=snapshot,
        output_image=args.output_image,
        gradient_arrow_scale=args.gradient_arrow_scale,
        max_map_points_plot=args.max_map_points_plot,
    )

    zoom_groups = build_zoom_groups(snapshot, max_groups=args.max_zoom_groups)
    output_zoom_image = args.output_zoom_image
    if output_zoom_image is None:
        output_zoom_image = args.output_image.with_name(args.output_image.stem + "_zoom.png")
    plot_zoom_overlay(
        map_points=map_points,
        snapshot=snapshot,
        zoom_groups=zoom_groups,
        output_image=output_zoom_image,
        gradient_arrow_scale=args.gradient_arrow_scale,
        max_map_points_plot=args.max_map_points_plot,
        zoom_margin_xy=args.zoom_margin_xy,
        zoom_margin_z=args.zoom_margin_z,
    )

    stats = {
        "duration_sec": args.duration_sec,
        "sample_message_count": sample_message_count,
        "map_points": int(map_points.shape[0]),
        "map_xy_occ_ratio_0p2m": _compute_xy_occ_ratio(map_points, resolution=0.2),
        "path_points": int(snapshot.path_points.shape[0]),
        "active_points": int(snapshot.sample_points.shape[0]),
        "max_penalty": float(np.max(snapshot.penalties)),
        "mean_penalty": float(np.mean(snapshot.penalties)),
        "min_clearance": float(np.min(snapshot.clearances)),
        "mean_clearance": float(np.mean(snapshot.clearances)),
        "control_point_indices": snapshot.control_point_indices.tolist(),
        "score": list(snapshot.score),
        "stamp_sec": snapshot.stamp_sec,
        "map_topic": args.map_topic,
        "path_topic": args.path_topic,
        "sample_topic": args.sample_topic,
        "output_zoom_image": str(output_zoom_image),
        "zoom_groups": [
            {
                "group_id": group.group_id,
                "sample_indices": group.sample_indices.tolist(),
                "path_indices": group.path_indices.tolist(),
                "penalty_sum": group.penalty_sum,
                "penalty_max": group.penalty_max,
                "clearance_min": group.clearance_min,
            }
            for group in zoom_groups
        ],
        "path_points_world": snapshot.path_points.tolist(),
        "sample_points_world": snapshot.sample_points.tolist(),
        "sample_gradients_world": snapshot.sample_gradients.tolist(),
        "sample_clearances": snapshot.clearances.tolist(),
        "sample_penalties": snapshot.penalties.tolist(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(args.output_image)
    print(output_zoom_image)
    print(args.output_json)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

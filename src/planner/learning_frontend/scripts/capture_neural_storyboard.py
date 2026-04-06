#!/usr/bin/python3

from __future__ import annotations

import argparse
import json
import math
import re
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
class SampleState:
    points: np.ndarray
    gradients: np.ndarray
    clearances: np.ndarray
    penalties: np.ndarray
    control_point_indices: np.ndarray
    stamp_sec: float


@dataclass
class StoryFrame:
    frame_id: int
    rel_time_sec: float
    wall_time_sec: float
    map_points: np.ndarray
    path_points: np.ndarray
    sample_points: np.ndarray
    sample_gradients: np.ndarray
    clearances: np.ndarray
    penalties: np.ndarray
    control_point_indices: np.ndarray


@dataclass
class Event:
    rel_time_sec: float
    event_type: str
    line: str


class NeuralStoryboardCapture(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("neural_storyboard_capture")
        self.args = args
        self.latest_map = np.zeros((0, 3), dtype=np.float32)
        self.latest_path = np.zeros((0, 3), dtype=np.float32)
        self.latest_samples: SampleState | None = None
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
        if parsed is None:
            return
        points, gradients, clearances, penalties, control_point_indices = parsed
        self.latest_samples = SampleState(
            points=points.copy(),
            gradients=gradients.copy(),
            clearances=clearances.copy(),
            penalties=penalties.copy(),
            control_point_indices=control_point_indices.copy(),
            stamp_sec=time.time(),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture a multi-snapshot storyboard of a neural-EGO run.")
    parser.add_argument("--map-topic", default="/map_generator/global_cloud")
    parser.add_argument("--path-topic", default="/drone_0_learning/optimizer_query_path")
    parser.add_argument("--sample-topic", default="/drone_0_learning/neural_field_samples")
    parser.add_argument("--output-image", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--duration-sec", type=float, default=24.0)
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--sample-fresh-sec", type=float, default=1.2)
    parser.add_argument("--log-time-offset-sec", type=float, default=0.0)
    parser.add_argument("--max-map-points-plot", type=int, default=70000)
    parser.add_argument("--gradient-arrow-scale", type=float, default=0.45)
    return parser


def parse_events(log_path: Path | None, log_time_offset_sec: float) -> tuple[list[Event], dict[str, int], int | None, int | None]:
    if log_path is None or not log_path.exists():
        return [], {}, None, None

    events: list[Event] = []
    counts: dict[str, int] = {}
    map_signature: int | None = None
    map_points: int | None = None
    current_ts: float | None = None
    event_zero: float | None = None

    event_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("shadow_success", re.compile(r"Neural shadow query success")),
        ("direct_apply", re.compile(r"Applying fresh direct-query neural guidance")),
        ("monitor_apply", re.compile(r"Applying fresh monitor neural guidance")),
        ("direct_fail", re.compile(r"Neural guidance attempt failed; source=direct_query")),
        ("monitor_fail", re.compile(r"Neural guidance attempt failed; source=monitor_samples")),
        ("plan_success", re.compile(r"plan_success=1")),
        ("plan_fail", re.compile(r"plan_success=0")),
    ]
    ts_pattern = re.compile(r"\[(\d+\.\d+)\]")
    map_pattern = re.compile(r"map_signature=(\d+)\s+points=(\d+)")

    for raw_line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        timestamp_match = ts_pattern.findall(raw_line)
        if timestamp_match:
            # The last bracketed float is the ROS timestamp for formatted log lines.
            try:
                candidate = float(timestamp_match[-1])
            except ValueError:
                candidate = None
            if candidate is not None and candidate > 1.0e8:
                current_ts = candidate
                if event_zero is None:
                    event_zero = candidate

        if map_signature is None:
            map_match = map_pattern.search(raw_line)
            if map_match:
                map_signature = int(map_match.group(1))
                map_points = int(map_match.group(2))
                if current_ts is not None and event_zero is None:
                    event_zero = current_ts

        for event_type, pattern in event_patterns:
            if not pattern.search(raw_line):
                continue
            if current_ts is None:
                continue
            if event_zero is None:
                event_zero = current_ts
            rel_time = current_ts - event_zero + log_time_offset_sec
            events.append(Event(rel_time_sec=rel_time, event_type=event_type, line=raw_line.strip()))
            counts[event_type] = counts.get(event_type, 0) + 1
            break

    return events, counts, map_signature, map_points


def capture_story_frames(args: argparse.Namespace) -> tuple[np.ndarray, list[StoryFrame], int]:
    rclpy.init(args=None)
    node = NeuralStoryboardCapture(args)
    start_time = time.time()
    target_times = np.linspace(0.12, 0.95, args.num_frames) * args.duration_sec
    frames: list[StoryFrame] = []
    next_frame = 0

    try:
        while rclpy.ok() and time.time() - start_time < args.duration_sec:
            rclpy.spin_once(node, timeout_sec=0.1)
            if next_frame >= len(target_times):
                continue
            rel_time = time.time() - start_time
            if rel_time < float(target_times[next_frame]):
                continue
            if node.latest_path.shape[0] < 2:
                continue

            fresh_samples = node.latest_samples
            sample_age = math.inf if fresh_samples is None else time.time() - fresh_samples.stamp_sec
            use_samples = fresh_samples is not None and sample_age <= args.sample_fresh_sec

            if use_samples:
                sample_points = fresh_samples.points.copy()
                sample_gradients = fresh_samples.gradients.copy()
                clearances = fresh_samples.clearances.copy()
                penalties = fresh_samples.penalties.copy()
                control_point_indices = fresh_samples.control_point_indices.copy()
            else:
                sample_points = np.zeros((0, 3), dtype=np.float32)
                sample_gradients = np.zeros((0, 3), dtype=np.float32)
                clearances = np.zeros((0,), dtype=np.float32)
                penalties = np.zeros((0,), dtype=np.float32)
                control_point_indices = np.zeros((0,), dtype=np.int32)

            frames.append(
                StoryFrame(
                    frame_id=next_frame + 1,
                    rel_time_sec=rel_time,
                    wall_time_sec=time.time(),
                    map_points=node.latest_map.copy(),
                    path_points=node.latest_path.copy(),
                    sample_points=sample_points,
                    sample_gradients=sample_gradients,
                    clearances=clearances,
                    penalties=penalties,
                    control_point_indices=control_point_indices,
                )
            )
            next_frame += 1
    finally:
        map_points = node.latest_map.copy()
        sample_message_count = node.sample_message_count
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if not frames:
        raise RuntimeError("did not receive any storyboard frames; try increasing --duration-sec")
    if map_points.shape[0] == 0:
        nonempty_frame_maps = [frame.map_points for frame in frames if frame.map_points.shape[0] > 0]
        if not nonempty_frame_maps:
            raise RuntimeError("did not receive any map/cloud points")
        map_points = nonempty_frame_maps[-1]

    return map_points, frames, sample_message_count


def plot_storyboard(
    args: argparse.Namespace,
    map_points: np.ndarray,
    frames: list[StoryFrame],
    events: list[Event],
    counts: dict[str, int],
    map_signature: int | None,
    log_map_points: int | None,
    sample_message_count: int,
) -> None:
    map_plot = _subsample(map_points, args.max_map_points_plot, seed=11)
    num_frames = len(frames)
    cols = min(2, num_frames)
    rows = int(math.ceil(num_frames / cols))

    fig = plt.figure(figsize=(13.5, 4.8 * rows + 3.4), dpi=180)
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1.0] * rows + [0.6], hspace=0.25, wspace=0.18)
    fig.suptitle(
        "Neural EGO Run Storyboard\n"
        f"frames={num_frames} duration={args.duration_sec:.1f}s "
        f"map_signature={map_signature if map_signature is not None else 'unknown'}",
        fontsize=14,
    )

    max_penalty_all = max((float(np.max(frame.penalties)) for frame in frames if frame.penalties.size > 0), default=1.0)
    event_styles = {
        "plan_success": ("#2ca02c", "o", 0),
        "plan_fail": ("#d62728", "x", 1),
        "shadow_success": ("#1f77b4", "^", 2),
        "direct_apply": ("#ff7f0e", "s", 3),
        "direct_fail": ("#8c2d04", "P", 4),
        "monitor_apply": ("#9467bd", "D", 5),
        "monitor_fail": ("#7f7f7f", "X", 6),
    }
    row_labels = [
        "plan ok",
        "plan fail",
        "shadow ok",
        "direct apply",
        "direct fail",
        "monitor apply",
        "monitor fail",
    ]

    for idx, frame in enumerate(frames):
        ax = fig.add_subplot(gs[idx // cols, idx % cols])
        frame_map = frame.map_points if frame.map_points.shape[0] > 0 else map_points
        frame_map_plot = _subsample(frame_map, args.max_map_points_plot, seed=11 + idx)
        ax.scatter(frame_map_plot[:, 0], frame_map_plot[:, 1], s=0.3, c="#d0d0d0", alpha=0.18, linewidths=0)
        ax.plot(frame.path_points[:, 0], frame.path_points[:, 1], color="#1f77b4", linewidth=2.0)
        ax.scatter(frame.path_points[0, 0], frame.path_points[0, 1], c="#2ca02c", s=28, marker="o")
        ax.scatter(frame.path_points[-1, 0], frame.path_points[-1, 1], c="#9467bd", s=30, marker="X")
        if frame.sample_points.shape[0] > 0:
            scatter = ax.scatter(
                frame.sample_points[:, 0],
                frame.sample_points[:, 1],
                c=frame.penalties,
                s=34.0 + 180.0 * (frame.penalties / max(max_penalty_all, 1.0e-6)),
                cmap="inferno",
                edgecolors="black",
                linewidths=0.35,
                zorder=3,
            )
            ax.quiver(
                frame.sample_points[:, 0],
                frame.sample_points[:, 1],
                frame.sample_gradients[:, 0],
                frame.sample_gradients[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1.0 / max(args.gradient_arrow_scale, 1.0e-6),
                color="#ff7f0e",
                width=0.004,
                alpha=0.9,
                zorder=4,
            )
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.75, pad=0.02)
            cbar.set_label("penalty", fontsize=8)
            cbar.ax.tick_params(labelsize=7)

        active_points = int(frame.sample_points.shape[0])
        max_penalty = float(np.max(frame.penalties)) if frame.penalties.size > 0 else 0.0
        min_clearance = float(np.min(frame.clearances)) if frame.clearances.size > 0 else float("nan")
        note = (
            f"t={frame.rel_time_sec:.1f}s  path={frame.path_points.shape[0]}  active={active_points}\n"
            f"max_penalty={max_penalty:.3f}  min_clearance="
            f"{min_clearance:.3f}m" if frame.clearances.size > 0 else f"t={frame.rel_time_sec:.1f}s  path={frame.path_points.shape[0]}  active=0\nno fresh neural samples"
        )
        ax.set_title(f"Frame {frame.frame_id}", fontsize=11)
        ax.text(
            0.02,
            0.02,
            note,
            transform=ax.transAxes,
            fontsize=8,
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 2.0},
        )
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)

    timeline_ax = fig.add_subplot(gs[rows, :])
    if events:
        end_time = max(max(event.rel_time_sec for event in events), max(frame.rel_time_sec for frame in frames)) + 0.5
    else:
        end_time = max(frame.rel_time_sec for frame in frames) + 0.5

    for event_type, (color, marker, row) in event_styles.items():
        relevant = [event.rel_time_sec for event in events if event.event_type == event_type]
        if not relevant:
            continue
        timeline_ax.scatter(relevant, np.full((len(relevant),), row, dtype=np.float32), color=color, marker=marker, s=46, label=event_type)

    for frame in frames:
        timeline_ax.axvline(frame.rel_time_sec, color="#6b6b6b", linestyle="--", linewidth=0.8, alpha=0.6)
        timeline_ax.text(frame.rel_time_sec, -0.65, f"F{frame.frame_id}", ha="center", va="top", fontsize=8, color="#4d4d4d")

    timeline_ax.set_xlim(0.0, end_time)
    timeline_ax.set_ylim(-1.0, len(row_labels) - 0.25)
    timeline_ax.set_yticks(np.arange(len(row_labels)))
    timeline_ax.set_yticklabels(row_labels, fontsize=8)
    timeline_ax.invert_yaxis()
    timeline_ax.set_xlabel("relative run time [s]")
    timeline_ax.set_title(
        "Run Timeline | "
        + ", ".join(f"{key}={counts.get(key, 0)}" for key in ["plan_success", "plan_fail", "shadow_success", "direct_apply", "direct_fail", "monitor_apply", "monitor_fail"]),
        fontsize=11,
    )
    timeline_ax.grid(True, axis="x", alpha=0.2)

    if counts:
        handles, labels = timeline_ax.get_legend_handles_labels()
        if handles:
            timeline_ax.legend(handles, labels, loc="upper right", ncol=4, fontsize=8)

    summary_text = (
        f"map_points={log_map_points if log_map_points is not None else int(map_points.shape[0])}  "
        f"xy_occ_ratio@0.2m={_compute_xy_occ_ratio(map_points, resolution=0.2):.3f}  "
        f"sample_msgs={sample_message_count}"
    )
    fig.text(0.01, 0.01, summary_text, fontsize=8, color="#4d4d4d")

    args.output_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_image, bbox_inches="tight")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    map_points, frames, sample_message_count = capture_story_frames(args)
    events, counts, map_signature, log_map_points = parse_events(args.log_file, args.log_time_offset_sec)
    plot_storyboard(args, map_points, frames, events, counts, map_signature, log_map_points, sample_message_count)

    stats = {
        "duration_sec": args.duration_sec,
        "num_frames": len(frames),
        "sample_message_count": sample_message_count,
        "map_points": int(map_points.shape[0]),
        "map_xy_occ_ratio_0p2m": _compute_xy_occ_ratio(map_points, resolution=0.2),
        "map_signature": map_signature,
        "log_map_points": log_map_points,
        "log_time_offset_sec": args.log_time_offset_sec,
        "counts": counts,
        "frames": [
            {
                "frame_id": frame.frame_id,
                "rel_time_sec": frame.rel_time_sec,
                "map_points": int(frame.map_points.shape[0]),
                "path_points": int(frame.path_points.shape[0]),
                "active_points": int(frame.sample_points.shape[0]),
                "max_penalty": float(np.max(frame.penalties)) if frame.penalties.size > 0 else 0.0,
                "min_clearance": float(np.min(frame.clearances)) if frame.clearances.size > 0 else None,
                "control_point_indices": frame.control_point_indices.tolist(),
            }
            for frame in frames
        ],
        "events_preview": [
            {
                "rel_time_sec": event.rel_time_sec,
                "event_type": event.event_type,
                "line": event.line,
            }
            for event in events[:60]
        ],
        "output_image": str(args.output_image),
        "log_file": str(args.log_file) if args.log_file is not None else None,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

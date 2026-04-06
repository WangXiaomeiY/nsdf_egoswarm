#!/usr/bin/python3

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Event:
    rel_time_sec: float
    event_type: str
    line: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compose a single storyboard image for one neural-EGO run.")
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--map-image", type=Path, required=True)
    parser.add_argument("--overlay-image", type=Path, required=True)
    parser.add_argument("--zoom-image", type=Path, required=True)
    parser.add_argument("--overlay-json", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--output-image", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--title", default="Neural EGO Run Storyboard")
    return parser


def parse_events(log_path: Path) -> tuple[list[Event], dict[str, int], int | None, int | None]:
    events: list[Event] = []
    counts: dict[str, int] = {}
    current_ts: float | None = None
    event_zero: float | None = None
    map_signature: int | None = None
    map_points: int | None = None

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

        for event_type, pattern in event_patterns:
            if not pattern.search(raw_line):
                continue
            if current_ts is None or event_zero is None:
                continue
            rel_time = current_ts - event_zero
            events.append(Event(rel_time_sec=rel_time, event_type=event_type, line=raw_line.strip()))
            counts[event_type] = counts.get(event_type, 0) + 1
            break

    return events, counts, map_signature, map_points


def first_event_time(events: list[Event], event_type: str) -> float | None:
    for event in events:
        if event.event_type == event_type:
            return event.rel_time_sec
    return None


def add_stage_annotations(ax: plt.Axes, events: list[Event]) -> None:
    stage_specs = [
        ("shadow_success", "First shadow query"),
        ("direct_apply", "First direct-query apply"),
        ("direct_fail", "First direct-query fallback"),
        ("monitor_apply", "First monitor apply"),
        ("monitor_fail", "First monitor fallback"),
    ]
    y_lookup = {
        "shadow_success": 2,
        "direct_apply": 3,
        "direct_fail": 4,
        "monitor_apply": 5,
        "monitor_fail": 6,
    }
    color_lookup = {
        "shadow_success": "#1f77b4",
        "direct_apply": "#ff7f0e",
        "direct_fail": "#8c2d04",
        "monitor_apply": "#9467bd",
        "monitor_fail": "#7f7f7f",
    }
    for event_type, label in stage_specs:
        rel_time = first_event_time(events, event_type)
        if rel_time is None:
            continue
        ax.annotate(
            label,
            xy=(rel_time, y_lookup[event_type]),
            xytext=(rel_time + 0.35, y_lookup[event_type] - 0.55),
            fontsize=8,
            color=color_lookup[event_type],
            arrowprops={"arrowstyle": "->", "lw": 0.8, "color": color_lookup[event_type]},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
        )


def compose_storyboard(args: argparse.Namespace) -> dict[str, object]:
    events, counts, map_signature, map_points = parse_events(args.log_file)
    overlay_stats = json.loads(args.overlay_json.read_text(encoding="utf-8"))
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))

    map_image = plt.imread(args.map_image)
    overlay_image = plt.imread(args.overlay_image)
    zoom_image = plt.imread(args.zoom_image)

    fig = plt.figure(figsize=(16, 12), dpi=180)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.75], hspace=0.2, wspace=0.08)
    fig.suptitle(args.title, fontsize=16)

    ax_map = fig.add_subplot(gs[0, 0])
    ax_map.imshow(map_image)
    ax_map.axis("off")
    ax_map.set_title(
        f"Environment Overview\nseed=1 map_signature={map_signature if map_signature is not None else 'unknown'}",
        fontsize=12,
    )

    ax_overlay = fig.add_subplot(gs[0, 1])
    ax_overlay.imshow(overlay_image)
    ax_overlay.axis("off")
    ax_overlay.set_title(
        "Representative Active Snapshot\npath + neural active points + gradients",
        fontsize=12,
    )

    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_zoom.imshow(zoom_image)
    ax_zoom.axis("off")
    ax_zoom.set_title("Local Zoom Of Active Region", fontsize=12)

    ax_text = fig.add_subplot(gs[1, 1])
    ax_text.axis("off")
    text_lines = [
        "Run Summary",
        f"- map_points: {map_points if map_points is not None else 'unknown'}",
        f"- plan_success: {counts.get('plan_success', 0)}",
        f"- plan_fail: {counts.get('plan_fail', 0)}",
        f"- shadow_success: {counts.get('shadow_success', 0)}",
        f"- direct_apply / direct_fail: {counts.get('direct_apply', 0)} / {counts.get('direct_fail', 0)}",
        f"- monitor_apply / monitor_fail: {counts.get('monitor_apply', 0)} / {counts.get('monitor_fail', 0)}",
        "",
        "Offline Field Metrics",
        f"- overall_mae: {metrics['overall_mae']:.4f}",
        f"- near_obstacle_mae: {metrics['near_obstacle_mae']:.4f}",
        f"- collision_acc: {metrics['collision_classification_accuracy']:.4f}",
        "",
        "Representative Snapshot",
        f"- active_points: {overlay_stats['active_points']}",
        f"- max_penalty: {overlay_stats['max_penalty']:.4f}",
        f"- min_clearance: {overlay_stats['min_clearance']:.4f} m",
        "",
        "Reading Guide",
        "- Green: successful replans",
        "- Red: failed replans / fallbacks",
        "- Blue: neural shadow query succeeded",
        "- Orange: direct-query guidance injected",
        "- Purple: monitor-sample guidance injected",
    ]
    ax_text.text(
        0.0,
        1.0,
        "\n".join(text_lines),
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
        bbox={"facecolor": "#f8f8f8", "edgecolor": "#d0d0d0", "boxstyle": "round,pad=0.6"},
    )

    ax_timeline = fig.add_subplot(gs[2, :])
    row_labels = [
        "plan ok",
        "plan fail",
        "shadow ok",
        "direct apply",
        "direct fail",
        "monitor apply",
        "monitor fail",
    ]
    event_styles = {
        "plan_success": ("#2ca02c", "o", 0),
        "plan_fail": ("#d62728", "x", 1),
        "shadow_success": ("#1f77b4", "^", 2),
        "direct_apply": ("#ff7f0e", "s", 3),
        "direct_fail": ("#8c2d04", "P", 4),
        "monitor_apply": ("#9467bd", "D", 5),
        "monitor_fail": ("#7f7f7f", "X", 6),
    }

    max_time = max((event.rel_time_sec for event in events), default=1.0) + 0.5
    for event_type, (color, marker, row) in event_styles.items():
        xs = [event.rel_time_sec for event in events if event.event_type == event_type]
        if not xs:
            continue
        ax_timeline.scatter(xs, np.full((len(xs),), row, dtype=np.float32), color=color, marker=marker, s=50, label=event_type)

    add_stage_annotations(ax_timeline, events)

    ax_timeline.set_xlim(0.0, max_time)
    ax_timeline.set_ylim(-0.7, len(row_labels) - 0.2)
    ax_timeline.set_yticks(np.arange(len(row_labels)))
    ax_timeline.set_yticklabels(row_labels, fontsize=9)
    ax_timeline.invert_yaxis()
    ax_timeline.set_xlabel("relative run time [s]")
    ax_timeline.set_title("Event Timeline For The Verified Live Run", fontsize=12)
    ax_timeline.grid(True, axis="x", alpha=0.25)
    handles, labels = ax_timeline.get_legend_handles_labels()
    if handles:
        ax_timeline.legend(handles, labels, loc="upper right", ncol=4, fontsize=8)

    args.output_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_image, bbox_inches="tight")

    return {
        "map_signature": map_signature,
        "map_points": map_points,
        "counts": counts,
        "first_shadow_success_sec": first_event_time(events, "shadow_success"),
        "first_direct_apply_sec": first_event_time(events, "direct_apply"),
        "first_direct_fail_sec": first_event_time(events, "direct_fail"),
        "first_monitor_apply_sec": first_event_time(events, "monitor_apply"),
        "first_monitor_fail_sec": first_event_time(events, "monitor_fail"),
        "output_image": str(args.output_image),
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    stats = compose_storyboard(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

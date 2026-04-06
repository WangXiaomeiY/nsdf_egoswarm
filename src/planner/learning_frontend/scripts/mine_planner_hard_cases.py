#!/home/wxm/miniconda3/envs/sdf/bin/python

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


TIMESTAMP_PATTERN = re.compile(r"\[(\d+\.\d+)\]")
SHADOW_SUCCESS_PATTERN = re.compile(
    r"Neural shadow query success\. traj_id=(-?\d+) points=(\d+) .* min_clearance=([-0-9.]+) "
    r"mean_clearance=([-0-9.]+) min_support=([-0-9.]+) mean_support=([-0-9.]+) "
    r"low_support_ratio=([-0-9.]+)"
)
DIRECT_TERM_PATTERN = re.compile(
    r"Direct neural obstacle term active\. samples=(\d+) min_distance=([-0-9.]+) mean_support=([-0-9.]+)"
)
SOLVER_ERROR_PATTERN = re.compile(r"Solver error\. Return = (-?\d+),")


@dataclass
class HardCaseEvent:
    timestamp_sec: float
    event_type: str
    severity: float
    details: dict[str, float | int | str]
    line: str


@dataclass
class RawFrame:
    frame_name: str
    timestamp_ns: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine planner hard-case windows from a ROS log and a recorded raw frame directory.")
    parser.add_argument("--log-file", type=Path, required=True, help="ROS log generated during the recorded run.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Recorded raw frame directory containing frame_*.npz.")
    parser.add_argument("--output-json", type=Path, required=True, help="Where to save the mined hard-case summary.")
    parser.add_argument("--pre-window-sec", type=float, default=0.40, help="Seconds of raw frames to keep before each hard event.")
    parser.add_argument("--post-window-sec", type=float, default=0.90, help="Seconds of raw frames to keep after each hard event.")
    parser.add_argument("--max-selected-frames", type=int, default=0, help="Optional cap on selected frames; 0 keeps all.")
    parser.add_argument("--shadow-low-support-threshold", type=float, default=0.45, help="Mean support threshold for risky shadow-query windows.")
    parser.add_argument("--shadow-low-support-ratio-threshold", type=float, default=0.35, help="Low-support ratio threshold for risky shadow-query windows.")
    parser.add_argument("--shadow-min-clearance-threshold", type=float, default=0.22, help="Min-clearance threshold for risky shadow-query windows.")
    parser.add_argument("--direct-mean-support-threshold", type=float, default=0.55, help="Mean support threshold for risky direct-term windows.")
    parser.add_argument("--direct-min-distance-threshold", type=float, default=0.22, help="Min-distance threshold for risky direct-term windows.")
    return parser


def _load_frame_timestamps(raw_dir: Path) -> list[RawFrame]:
    frames: list[RawFrame] = []
    for frame_path in sorted(raw_dir.glob("frame_*.npz")):
        with np.load(frame_path, allow_pickle=True) as loaded:
            timestamp_ns = int(np.asarray(loaded["timestamp_ns"], dtype=np.int64).reshape(-1)[0])
        frames.append(RawFrame(frame_name=frame_path.name, timestamp_ns=timestamp_ns))
    if not frames:
        raise FileNotFoundError(f"No raw frames found in {raw_dir}")
    return frames


def _extract_timestamp(line: str) -> float | None:
    matches = TIMESTAMP_PATTERN.findall(line)
    if not matches:
        return None
    try:
        candidate = float(matches[-1])
    except ValueError:
        return None
    return candidate if candidate > 1.0e8 else None


def _parse_events(args: argparse.Namespace) -> list[HardCaseEvent]:
    events: list[HardCaseEvent] = []
    for raw_line in args.log_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        timestamp_sec = _extract_timestamp(raw_line)
        if timestamp_sec is None:
            continue

        solver_match = SOLVER_ERROR_PATTERN.search(raw_line)
        if solver_match:
            code = int(solver_match.group(1))
            severity = 1.0 if code == -1008 else 0.8
            events.append(
                HardCaseEvent(
                    timestamp_sec=timestamp_sec,
                    event_type="solver_error",
                    severity=severity,
                    details={"code": code},
                    line=raw_line.strip(),
                )
            )
            continue

        if "Neural-primary rebound replan aborted" in raw_line:
            events.append(
                HardCaseEvent(
                    timestamp_sec=timestamp_sec,
                    event_type="replan_abort",
                    severity=0.9,
                    details={},
                    line=raw_line.strip(),
                )
            )
            continue

        if "Neural-primary safety triggered hover" in raw_line:
            events.append(
                HardCaseEvent(
                    timestamp_sec=timestamp_sec,
                    event_type="neural_hover",
                    severity=0.9,
                    details={},
                    line=raw_line.strip(),
                )
            )
            continue

        if "to EMERGENCY_STOP" in raw_line:
            events.append(
                HardCaseEvent(
                    timestamp_sec=timestamp_sec,
                    event_type="emergency_stop",
                    severity=1.0,
                    details={},
                    line=raw_line.strip(),
                )
            )
            continue

        shadow_match = SHADOW_SUCCESS_PATTERN.search(raw_line)
        if shadow_match:
            min_clearance = float(shadow_match.group(3))
            mean_support = float(shadow_match.group(6))
            low_support_ratio = float(shadow_match.group(7))
            is_hard = (
                mean_support <= args.shadow_low_support_threshold
                or low_support_ratio >= args.shadow_low_support_ratio_threshold
                or min_clearance <= args.shadow_min_clearance_threshold
            )
            if is_hard:
                severity = max(
                    0.4,
                    args.shadow_low_support_threshold - mean_support,
                    low_support_ratio - args.shadow_low_support_ratio_threshold,
                    args.shadow_min_clearance_threshold - min_clearance,
                )
                events.append(
                    HardCaseEvent(
                        timestamp_sec=timestamp_sec,
                        event_type="shadow_risk",
                        severity=float(severity),
                        details={
                            "traj_id": int(shadow_match.group(1)),
                            "points": int(shadow_match.group(2)),
                            "min_clearance": min_clearance,
                            "mean_clearance": float(shadow_match.group(4)),
                            "min_support": float(shadow_match.group(5)),
                            "mean_support": mean_support,
                            "low_support_ratio": low_support_ratio,
                        },
                        line=raw_line.strip(),
                    )
                )
            continue

        direct_match = DIRECT_TERM_PATTERN.search(raw_line)
        if direct_match:
            min_distance = float(direct_match.group(2))
            mean_support = float(direct_match.group(3))
            is_hard = (
                mean_support <= args.direct_mean_support_threshold
                or min_distance <= args.direct_min_distance_threshold
            )
            if is_hard:
                severity = max(
                    0.3,
                    args.direct_mean_support_threshold - mean_support,
                    args.direct_min_distance_threshold - min_distance,
                )
                events.append(
                    HardCaseEvent(
                        timestamp_sec=timestamp_sec,
                        event_type="direct_term_risk",
                        severity=float(severity),
                        details={
                            "samples": int(direct_match.group(1)),
                            "min_distance": min_distance,
                            "mean_support": mean_support,
                        },
                        line=raw_line.strip(),
                    )
                )
    return events


def _select_frames(
    frames: list[RawFrame],
    events: list[HardCaseEvent],
    pre_window_sec: float,
    post_window_sec: float,
    max_selected_frames: int,
) -> tuple[list[dict[str, object]], list[dict[str, float]]]:
    if not events:
        return [], []

    selected: list[dict[str, object]] = []
    windows: list[dict[str, float]] = []
    for event in events:
        windows.append(
            {
                "event_type": event.event_type,
                "start_sec": event.timestamp_sec - pre_window_sec,
                "end_sec": event.timestamp_sec + post_window_sec,
                "severity": event.severity,
            }
        )

    frame_hits: dict[str, dict[str, object]] = {}
    for frame in frames:
        frame_sec = frame.timestamp_ns * 1.0e-9
        matched_types: list[str] = []
        matched_severity = 0.0
        for event in events:
            if event.timestamp_sec - pre_window_sec <= frame_sec <= event.timestamp_sec + post_window_sec:
                matched_types.append(event.event_type)
                matched_severity = max(matched_severity, float(event.severity))
        if not matched_types:
            continue
        frame_hits[frame.frame_name] = {
            "frame_name": frame.frame_name,
            "timestamp_ns": frame.timestamp_ns,
            "matched_event_types": sorted(set(matched_types)),
            "max_event_severity": round(matched_severity, 4),
        }

    selected = sorted(
        frame_hits.values(),
        key=lambda item: (int(item["timestamp_ns"]), str(item["frame_name"])),
    )
    if max_selected_frames > 0 and len(selected) > max_selected_frames:
        selected = sorted(
            selected,
            key=lambda item: (-float(item["max_event_severity"]), int(item["timestamp_ns"]), str(item["frame_name"])),
        )[:max_selected_frames]
        selected = sorted(selected, key=lambda item: (int(item["timestamp_ns"]), str(item["frame_name"])))
    return selected, windows


def main() -> None:
    args = build_parser().parse_args()
    if not args.log_file.is_file():
        raise FileNotFoundError(f"log file not found: {args.log_file}")
    if not args.raw_dir.is_dir():
        raise FileNotFoundError(f"raw dir not found: {args.raw_dir}")

    frames = _load_frame_timestamps(args.raw_dir)
    events = _parse_events(args)
    selected_frames, windows = _select_frames(
        frames,
        events,
        pre_window_sec=float(args.pre_window_sec),
        post_window_sec=float(args.post_window_sec),
        max_selected_frames=int(args.max_selected_frames),
    )

    event_counts: dict[str, int] = {}
    for event in events:
        event_counts[event.event_type] = event_counts.get(event.event_type, 0) + 1

    summary = {
        "log_file": str(args.log_file),
        "raw_dir": str(args.raw_dir),
        "num_raw_frames": len(frames),
        "num_events": len(events),
        "event_counts": event_counts,
        "selected_frame_count": len(selected_frames),
        "selected_frame_names": [item["frame_name"] for item in selected_frames],
        "selected_frames": selected_frames,
        "event_windows": windows,
        "events": [asdict(event) for event in events],
        "config": {
            "pre_window_sec": float(args.pre_window_sec),
            "post_window_sec": float(args.post_window_sec),
            "max_selected_frames": int(args.max_selected_frames),
            "shadow_low_support_threshold": float(args.shadow_low_support_threshold),
            "shadow_low_support_ratio_threshold": float(args.shadow_low_support_ratio_threshold),
            "shadow_min_clearance_threshold": float(args.shadow_min_clearance_threshold),
            "direct_mean_support_threshold": float(args.direct_mean_support_threshold),
            "direct_min_distance_threshold": float(args.direct_min_distance_threshold),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"mined {len(events)} hard events and selected {len(selected_frames)} / {len(frames)} frames "
        f"into {args.output_json}"
    )


if __name__ == "__main__":
    main()

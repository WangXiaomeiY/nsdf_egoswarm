#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


@dataclass
class GuidanceSample:
    point: np.ndarray
    direction: np.ndarray
    clearance: float
    penalty: float
    control_point_index: int


def _parse_samples(data: Iterable[float]) -> list[GuidanceSample]:
    values = list(float(v) for v in data)
    if not values:
        return []
    width = 9 if len(values) % 9 == 0 else 8 if len(values) % 8 == 0 else 0
    if width == 0:
        return []

    samples: list[GuidanceSample] = []
    for offset in range(0, len(values), width):
        point = np.asarray(values[offset : offset + 3], dtype=np.float64)
        direction = np.asarray(values[offset + 3 : offset + 6], dtype=np.float64)
        clearance = float(values[offset + 6])
        penalty = float(values[offset + 7])
        control_point_index = int(round(values[offset + 8])) if width == 9 else -1
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-6 or not np.all(np.isfinite(point)) or not np.all(np.isfinite(direction)):
            continue
        samples.append(
            GuidanceSample(
                point=point,
                direction=direction / norm,
                clearance=clearance,
                penalty=penalty,
                control_point_index=control_point_index,
            )
        )
    return samples


class GuidanceComparisonNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("guidance_direction_comparison")
        self.args = args
        self.latest_neural: list[GuidanceSample] = []
        self.latest_classic: list[GuidanceSample] = []
        self.latest_neural_time: float | None = None
        self.latest_classic_time: float | None = None
        self.last_compared_pair: tuple[int, int] | None = None

        self.event_count = 0
        self.total_matches = 0
        self.sum_cosine = 0.0
        self.sum_abs_cosine = 0.0
        self.aligned_count = 0
        self.opposite_count = 0
        self.index_matched_count = 0
        self.nearest_matched_count = 0

        self.output_path = Path(args.output).expanduser()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.create_subscription(Float32MultiArray, args.neural_topic, self.neural_callback, 10)
        self.create_subscription(Float32MultiArray, args.classic_topic, self.classic_callback, 10)
        self.deadline = self.get_clock().now().nanoseconds + int(args.duration * 1e9)
        self.create_timer(0.2, self.timer_callback)

        self.get_logger().info(
            f"compare guidance directions: neural={args.neural_topic} classic={args.classic_topic} "
            f"duration={args.duration:.1f}s freshness={args.freshness:.2f}s"
        )

    def neural_callback(self, msg: Float32MultiArray) -> None:
        self.latest_neural = _parse_samples(msg.data)
        self.latest_neural_time = self.get_clock().now().nanoseconds / 1e9
        self.try_compare()

    def classic_callback(self, msg: Float32MultiArray) -> None:
        self.latest_classic = _parse_samples(msg.data)
        self.latest_classic_time = self.get_clock().now().nanoseconds / 1e9
        self.try_compare()

    def timer_callback(self) -> None:
        if self.get_clock().now().nanoseconds >= self.deadline:
            self.finish_and_shutdown()

    def _is_fresh(self, timestamp: float | None, now_sec: float) -> bool:
        return timestamp is not None and (now_sec - timestamp) <= self.args.freshness

    def try_compare(self) -> None:
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if not self._is_fresh(self.latest_neural_time, now_sec) or not self._is_fresh(self.latest_classic_time, now_sec):
            return

        pair_key = (
            int(round((self.latest_neural_time or 0.0) * 1000.0)),
            int(round((self.latest_classic_time or 0.0) * 1000.0)),
        )
        if pair_key == self.last_compared_pair:
            return
        self.last_compared_pair = pair_key

        neural_samples = self.latest_neural
        classic_samples = self.latest_classic
        if not neural_samples or not classic_samples:
            return

        classic_by_index = {
            sample.control_point_index: sample
            for sample in classic_samples
            if sample.control_point_index >= 0
        }
        used_classic_indices: set[int] = set()
        cosine_values: list[float] = []
        index_matches = 0
        nearest_matches = 0

        for neural_sample in neural_samples:
            classic_sample = None
            if neural_sample.control_point_index >= 0 and neural_sample.control_point_index in classic_by_index:
                classic_sample = classic_by_index[neural_sample.control_point_index]
                used_classic_indices.add(classic_sample.control_point_index)
                index_matches += 1
            else:
                best_dist = math.inf
                best_sample: GuidanceSample | None = None
                for candidate in classic_samples:
                    if candidate.control_point_index in used_classic_indices:
                        continue
                    dist = float(np.linalg.norm(neural_sample.point - candidate.point))
                    if dist < best_dist:
                        best_dist = dist
                        best_sample = candidate
                if best_sample is not None and best_dist <= self.args.max_match_distance:
                    classic_sample = best_sample
                    if classic_sample.control_point_index >= 0:
                        used_classic_indices.add(classic_sample.control_point_index)
                    nearest_matches += 1

            if classic_sample is None:
                continue

            cosine = float(np.clip(np.dot(neural_sample.direction, classic_sample.direction), -1.0, 1.0))
            cosine_values.append(cosine)

        if not cosine_values:
            self.get_logger().info("direction comparison: no matched samples in this event")
            return

        mean_cosine = float(np.mean(cosine_values))
        opposite_count = sum(1 for value in cosine_values if value < 0.0)
        aligned_count = sum(1 for value in cosine_values if value > 0.5)

        self.event_count += 1
        self.total_matches += len(cosine_values)
        self.sum_cosine += float(np.sum(cosine_values))
        self.sum_abs_cosine += float(np.sum(np.abs(cosine_values)))
        self.aligned_count += aligned_count
        self.opposite_count += opposite_count
        self.index_matched_count += index_matches
        self.nearest_matched_count += nearest_matches

        self.get_logger().info(
            "direction compare event="
            f"{self.event_count} matches={len(cosine_values)} mean_cos={mean_cosine:.3f} "
            f"aligned(>0.5)={aligned_count} opposite(<0)={opposite_count} "
            f"index_matches={index_matches} nearest_matches={nearest_matches}"
        )

    def build_summary(self) -> dict:
        mean_cosine = self.sum_cosine / self.total_matches if self.total_matches > 0 else None
        mean_abs_cosine = self.sum_abs_cosine / self.total_matches if self.total_matches > 0 else None
        aligned_ratio = self.aligned_count / self.total_matches if self.total_matches > 0 else None
        opposite_ratio = self.opposite_count / self.total_matches if self.total_matches > 0 else None
        return {
            "events": self.event_count,
            "total_matches": self.total_matches,
            "mean_cosine": mean_cosine,
            "mean_abs_cosine": mean_abs_cosine,
            "aligned_ratio_cos_gt_0p5": aligned_ratio,
            "opposite_ratio_cos_lt_0": opposite_ratio,
            "index_matched_count": self.index_matched_count,
            "nearest_matched_count": self.nearest_matched_count,
            "neural_topic": self.args.neural_topic,
            "classic_topic": self.args.classic_topic,
            "duration_sec": self.args.duration,
            "freshness_sec": self.args.freshness,
            "max_match_distance": self.args.max_match_distance,
        }

    def finish_and_shutdown(self) -> None:
        summary = self.build_summary()
        self.output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.get_logger().info(f"saved guidance comparison summary to {self.output_path}")
        self.get_logger().info(json.dumps(summary, indent=2))
        rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare neural guidance directions against classic obstacle directions.")
    parser.add_argument("--neural-topic", default="/drone_0_learning/neural_field_samples")
    parser.add_argument("--classic-topic", default="/drone_0_learning/classic_field_samples")
    parser.add_argument("--duration", type=float, default=35.0)
    parser.add_argument("--freshness", type=float, default=0.75)
    parser.add_argument("--max-match-distance", type=float, default=0.45)
    parser.add_argument("--output", default="/tmp/guidance_direction_compare.json")
    args = parser.parse_args()

    rclpy.init()
    node = GuidanceComparisonNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.finish_and_shutdown()


if __name__ == "__main__":
    main()

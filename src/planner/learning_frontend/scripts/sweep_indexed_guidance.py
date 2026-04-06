#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CHECKPOINT = WORKSPACE_ROOT / "neural_field_ego" / "outputs" / "real_depth_field" / "best.pt"
DEFAULT_OUTPUT_ROOT = Path("/tmp/lf_indexed_sweeps")

RECEIVED_PATTERN = re.compile(
    r"Received (\d+) neural field samples for optimizer guidance \((\d+) indexed\)"
)
PUBLISHED_PATTERN = re.compile(r"published_samples=(\d+)")
MAP_SIGNATURE_PATTERN = re.compile(r"map_signature=(\d+) points=(\d+)")


@dataclass(frozen=True)
class SweepProfile:
    name: str
    launch_args: dict[str, str]


@dataclass
class SweepRunMetrics:
    profile: str
    map_generator_seed: str
    map_signature: str | None
    map_point_count: int | None
    exit_code: int
    timed_out: bool
    received_events: int
    received_avg: float | None
    received_max: int | None
    indexed_avg: float | None
    published_avg: float | None
    apply_count: int
    fallback_count: int
    solver_error_count: int
    plan_success_0: int
    plan_success_1: int
    success_ratio: float | None
    optimizer_query_logs: int
    log_path: str


@dataclass
class SweepProfileSummary:
    profile: str
    num_runs: int
    distinct_map_signatures: int
    timed_out_runs: int
    solver_error_total: int
    fallback_total: int
    apply_total: int
    plan_success_0_total: int
    plan_success_1_total: int
    mean_success_ratio: float | None
    min_success_ratio: float | None
    mean_received_avg: float | None
    mean_indexed_avg: float | None
    mean_published_avg: float | None


@dataclass
class SweepSeedSummary:
    map_generator_seed: str
    best_profile: str | None
    best_success_ratio: float | None
    best_fallback_count: int | None
    best_solver_error_count: int | None


DEFAULT_PROFILES = [
    SweepProfile(
        name="spatial_baseline",
        launch_args={
            "use_indexed_neural_guidance": "false",
        },
    ),
    SweepProfile(
        name="indexed_default",
        launch_args={
            "use_indexed_neural_guidance": "true",
        },
    ),
    SweepProfile(
        name="indexed_tight",
        launch_args={
            "use_indexed_neural_guidance": "true",
            "indexed_neural_guidance_weight_scale": "0.25",
            "indexed_guidance_max_alignment_distance": "0.25",
            "indexed_guidance_min_penalty": "0.05",
            "indexed_guidance_max_distance_gap": "0.12",
        },
    ),
    SweepProfile(
        name="indexed_balanced",
        launch_args={
            "use_indexed_neural_guidance": "true",
            "indexed_neural_guidance_weight_scale": "0.30",
            "indexed_guidance_max_alignment_distance": "0.28",
            "indexed_guidance_min_penalty": "0.04",
            "indexed_guidance_max_distance_gap": "0.16",
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep indexed neural guidance launch settings.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Checkpoint used by neural_cost_monitor.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=70,
        help="Timeout for each ros2 launch run.",
    )
    parser.add_argument(
        "--safe-margin",
        type=float,
        default=1.2,
        help="Neural safe margin passed to the launch file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory used for logs and summary artifacts.",
    )
    parser.add_argument(
        "--profile",
        action="append",
        choices=[profile.name for profile in DEFAULT_PROFILES],
        help="Optional subset of built-in profiles to run.",
    )
    parser.add_argument(
        "--map-generator-seed",
        action="append",
        type=float,
        dest="map_generator_seeds",
        help="Map generator seed. Pass multiple times to run multiple random-forest maps.",
    )
    return parser.parse_args()


def selected_profiles(names: list[str] | None) -> list[SweepProfile]:
    if not names:
        return DEFAULT_PROFILES
    wanted = set(names)
    return [profile for profile in DEFAULT_PROFILES if profile.name in wanted]


def selected_map_generator_seeds(seeds: list[float] | None) -> list[float]:
    if not seeds:
        return [1.0, 2.0, 3.0]
    return seeds


def format_seed_value(seed: float) -> str:
    if float(seed).is_integer():
        return str(int(seed))
    return f"{seed:g}"


def format_seed_label(seed: float) -> str:
    return format_seed_value(seed).replace("-", "m").replace(".", "p")


def build_launch_command(
    checkpoint: Path,
    timeout_sec: int,
    safe_margin: float,
    map_generator_seed: float,
    log_path: Path,
    profile: SweepProfile,
) -> str:
    launch_args = {
        "enable_neural_monitor": "true",
        "neural_checkpoint_path": str(checkpoint),
        "use_neural_optimizer_guidance": "true",
        "neural_safe_margin": f"{safe_margin}",
        "map_generator_seed": format_seed_value(map_generator_seed),
    }
    launch_args.update(profile.launch_args)
    launch_args_text = " ".join(
        f"{key}:={shlex.quote(value)}" for key, value in sorted(launch_args.items())
    )
    return (
        "source /opt/ros/humble/setup.bash && "
        f"source {shlex.quote(str(WORKSPACE_ROOT / 'install' / 'setup.bash'))} && "
        "export ROS_LOG_DIR=/tmp/ros_logs && "
        f"timeout {timeout_sec}s ros2 launch learning_frontend dummy_ego_in_sim.launch.py "
        f"{launch_args_text} > {shlex.quote(str(log_path))} 2>&1"
    )


def parse_metrics(
    profile: SweepProfile,
    map_generator_seed: float,
    exit_code: int,
    log_path: Path,
) -> SweepRunMetrics:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    received_pairs = [tuple(map(int, match.groups())) for match in RECEIVED_PATTERN.finditer(text)]
    published_samples = [int(match.group(1)) for match in PUBLISHED_PATTERN.finditer(text)]
    map_signature_match = MAP_SIGNATURE_PATTERN.search(text)
    success_0 = text.count("plan_success=0")
    success_1 = text.count("plan_success=1")
    success_total = success_0 + success_1

    def _mean_or_none(values: list[int]) -> float | None:
        return round(statistics.fmean(values), 2) if values else None

    return SweepRunMetrics(
        profile=profile.name,
        map_generator_seed=format_seed_value(map_generator_seed),
        map_signature=map_signature_match.group(1) if map_signature_match else None,
        map_point_count=int(map_signature_match.group(2)) if map_signature_match else None,
        exit_code=exit_code,
        timed_out=exit_code == 124,
        received_events=len(received_pairs),
        received_avg=_mean_or_none([value for value, _ in received_pairs]),
        received_max=max((value for value, _ in received_pairs), default=None),
        indexed_avg=_mean_or_none([value for _, value in received_pairs]),
        published_avg=_mean_or_none(published_samples),
        apply_count=text.count("Applying fresh neural guidance during rebound replan."),
        fallback_count=text.count(
            "Neural guidance attempt failed; retrying rebound replan with classical obstacle cost only."
        ),
        solver_error_count=text.count("Solver error. Return = -1008"),
        plan_success_0=success_0,
        plan_success_1=success_1,
        success_ratio=round(success_1 / success_total, 4) if success_total > 0 else None,
        optimizer_query_logs=text.count("query_source=optimizer_query_path"),
        log_path=str(log_path),
    )


def summarize_profile(metrics_list: list[SweepRunMetrics], profile_name: str) -> SweepProfileSummary:
    profile_metrics = [metrics for metrics in metrics_list if metrics.profile == profile_name]

    def _mean_or_none(values: list[float | None]) -> float | None:
        numeric = [value for value in values if value is not None]
        return round(statistics.fmean(numeric), 4) if numeric else None

    success_ratios = [metrics.success_ratio for metrics in profile_metrics if metrics.success_ratio is not None]
    return SweepProfileSummary(
        profile=profile_name,
        num_runs=len(profile_metrics),
        distinct_map_signatures=len({m.map_signature for m in profile_metrics if m.map_signature is not None}),
        timed_out_runs=sum(1 for metrics in profile_metrics if metrics.timed_out),
        solver_error_total=sum(metrics.solver_error_count for metrics in profile_metrics),
        fallback_total=sum(metrics.fallback_count for metrics in profile_metrics),
        apply_total=sum(metrics.apply_count for metrics in profile_metrics),
        plan_success_0_total=sum(metrics.plan_success_0 for metrics in profile_metrics),
        plan_success_1_total=sum(metrics.plan_success_1 for metrics in profile_metrics),
        mean_success_ratio=_mean_or_none(success_ratios),
        min_success_ratio=round(min(success_ratios), 4) if success_ratios else None,
        mean_received_avg=_mean_or_none([metrics.received_avg for metrics in profile_metrics]),
        mean_indexed_avg=_mean_or_none([metrics.indexed_avg for metrics in profile_metrics]),
        mean_published_avg=_mean_or_none([metrics.published_avg for metrics in profile_metrics]),
    )


def rank_key(summary: SweepProfileSummary) -> tuple[int, int, int, float, int]:
    mean_success_ratio = summary.mean_success_ratio if summary.mean_success_ratio is not None else -1.0
    return (
        summary.solver_error_total,
        summary.timed_out_runs,
        summary.fallback_total,
        -mean_success_ratio,
        -summary.plan_success_1_total,
    )


def run_rank_key(metrics: SweepRunMetrics) -> tuple[int, int, float, int]:
    success_ratio = metrics.success_ratio if metrics.success_ratio is not None else -1.0
    return (
        metrics.solver_error_count,
        metrics.fallback_count,
        -success_ratio,
        -metrics.plan_success_1,
    )


def summarize_seed(metrics_list: list[SweepRunMetrics], map_generator_seed: str) -> SweepSeedSummary:
    seed_metrics = [metrics for metrics in metrics_list if metrics.map_generator_seed == map_generator_seed]
    if not seed_metrics:
        return SweepSeedSummary(
            map_generator_seed=map_generator_seed,
            best_profile=None,
            best_success_ratio=None,
            best_fallback_count=None,
            best_solver_error_count=None,
        )

    best_metrics = min(seed_metrics, key=run_rank_key)
    return SweepSeedSummary(
        map_generator_seed=map_generator_seed,
        best_profile=best_metrics.profile,
        best_success_ratio=best_metrics.success_ratio,
        best_fallback_count=best_metrics.fallback_count,
        best_solver_error_count=best_metrics.solver_error_count,
    )


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    profiles = selected_profiles(args.profile)
    map_generator_seeds = selected_map_generator_seeds(args.map_generator_seeds)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = args.output_root.expanduser().resolve() / f"sweep_{timestamp}"
    run_root.mkdir(parents=True, exist_ok=True)

    metrics_list: list[SweepRunMetrics] = []
    for map_generator_seed in map_generator_seeds:
        seed_label = format_seed_label(map_generator_seed)
        for profile in profiles:
            log_path = run_root / f"{profile.name}_seed_{seed_label}.log"
            command = build_launch_command(
                checkpoint=checkpoint,
                timeout_sec=args.timeout_sec,
                safe_margin=args.safe_margin,
                map_generator_seed=map_generator_seed,
                log_path=log_path,
                profile=profile,
            )
            print(f"[run] {profile.name} seed={format_seed_value(map_generator_seed)}")
            completed = subprocess.run(
                ["/bin/bash", "-lc", command],
                cwd=WORKSPACE_ROOT,
                env=os.environ.copy(),
                check=False,
            )
            metrics = parse_metrics(profile, map_generator_seed, completed.returncode, log_path)
            metrics_list.append(metrics)
            print(
                f"  exit={metrics.exit_code} success_ratio={metrics.success_ratio} "
                f"fallback={metrics.fallback_count} solver={metrics.solver_error_count} "
                f"received_avg={metrics.received_avg} map_signature={metrics.map_signature}"
            )

    profile_summaries = [summarize_profile(metrics_list, profile.name) for profile in profiles]
    seed_summaries = [
        summarize_seed(metrics_list, format_seed_value(map_generator_seed))
        for map_generator_seed in map_generator_seeds
    ]
    best_profile = min(profile_summaries, key=rank_key).profile if profile_summaries else None

    summary = {
        "checkpoint": str(checkpoint),
        "timeout_sec": args.timeout_sec,
        "safe_margin": args.safe_margin,
        "map_generator_seeds": [format_seed_value(seed) for seed in map_generator_seeds],
        "runs": [asdict(metrics) for metrics in metrics_list],
        "profile_summary": [asdict(profile_summary) for profile_summary in profile_summaries],
        "best_profile_by_seed": [asdict(seed_summary) for seed_summary in seed_summaries],
        "best_profile": best_profile,
    }

    summary_json_path = run_root / "summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_md_path = run_root / "summary.md"
    lines = [
        "# Indexed Guidance Sweep",
        "",
        f"- checkpoint: `{checkpoint}`",
        f"- timeout_sec: `{args.timeout_sec}`",
        f"- safe_margin: `{args.safe_margin}`",
        f"- map_generator_seeds: `{', '.join(summary['map_generator_seeds'])}`",
        f"- best_profile: `{best_profile}`",
        "",
        "## Profile Summary",
        "",
        "| profile | runs | distinct_maps | mean_success_ratio | min_success_ratio | fallback_total | solver_total | mean_received_avg | mean_indexed_avg | mean_published_avg |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for profile_summary in sorted(profile_summaries, key=rank_key):
        lines.append(
            "| {profile} | {num_runs} | {distinct_map_signatures} | {mean_success_ratio} | {min_success_ratio} | "
            "{fallback_total} | {solver_error_total} | {mean_received_avg} | "
            "{mean_indexed_avg} | {mean_published_avg} |".format(
                **asdict(profile_summary)
            )
        )

    lines.extend(
        [
            "",
            "## Best By Seed",
            "",
            "| seed | best_profile | success_ratio | fallback | solver |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for seed_summary in seed_summaries:
        lines.append(
            "| {map_generator_seed} | {best_profile} | {best_success_ratio} | "
            "{best_fallback_count} | {best_solver_error_count} |".format(
                **asdict(seed_summary)
            )
        )

    lines.extend(
        [
            "",
            "## Per-Run Details",
            "",
            "| profile | seed | map_signature | map_points | success_ratio | fallback | solver | received_avg | indexed_avg | published_avg | log |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for metrics in sorted(metrics_list, key=lambda item: (item.profile, item.map_generator_seed)):
        lines.append(
            "| {profile} | {map_generator_seed} | {map_signature} | {map_point_count} | {success_ratio} | {fallback_count} | "
            "{solver_error_count} | {received_avg} | {indexed_avg} | {published_avg} | "
            "`{log_path}` |".format(**asdict(metrics))
        )
    summary_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[done] summary: {summary_json_path}")
    print(f"[done] markdown: {summary_md_path}")


if __name__ == "__main__":
    main()

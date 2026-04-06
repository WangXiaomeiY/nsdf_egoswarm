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
DEFAULT_OUTPUT_ROOT = Path("/tmp/lf_direct_query_sweeps")

CACHED_PATTERN = re.compile(
    r"Cached (\d+) active direct-query neural guidance samples from traj_id=(\d+)\. max_penalty=([0-9.]+)"
)
SUCCESS_PATTERN = re.compile(
    r"Neural shadow query success\. traj_id=(\d+) points=(\d+) .* min_clearance=([0-9.]+) mean_clearance=([0-9.]+) .* successes=(\d+)"
)
INACTIVE_PATTERN = re.compile(
    r"Direct-query neural guidance inactive for traj_id=(\d+)\. max_penalty=([0-9.]+)"
)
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
    cached_count: int
    inactive_count: int
    apply_count: int
    fail_count: int
    success_count: int
    cached_avg_samples: float | None
    cached_max_samples: int | None
    cached_mean_max_penalty: float | None
    success_mean_min_clearance: float | None
    success_min_min_clearance: float | None
    success_mean_clearance: float | None
    plan_success_0: int
    plan_success_1: int
    success_ratio: float | None
    log_path: str


@dataclass
class SweepProfileSummary:
    profile: str
    num_runs: int
    distinct_map_signatures: int
    timed_out_runs: int
    fail_total: int
    apply_total: int
    cached_total: int
    inactive_total: int
    mean_success_ratio: float | None
    min_success_ratio: float | None
    mean_cached_avg_samples: float | None
    mean_cached_max_penalty: float | None
    mean_success_min_clearance: float | None


DEFAULT_PROFILES = [
    SweepProfile(
        name="direct_default",
        launch_args={
            "use_neural_optimizer_guidance": "true",
            "use_neural_direct_query_guidance": "true",
            "lambda_neural_guidance": "0.15",
            "neural_direct_query_safe_margin": "0.30",
        },
    ),
    SweepProfile(
        name="direct_tuned",
        launch_args={
            "use_neural_optimizer_guidance": "true",
            "use_neural_direct_query_guidance": "true",
            "lambda_neural_guidance": "0.05",
            "neural_direct_query_safe_margin": "0.30",
        },
    ),
    SweepProfile(
        name="direct_soft",
        launch_args={
            "use_neural_optimizer_guidance": "true",
            "use_neural_direct_query_guidance": "true",
            "lambda_neural_guidance": "0.03",
            "neural_direct_query_safe_margin": "0.28",
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep direct-query neural guidance presets.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Checkpoint used by neural_cost_monitor.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=60,
        help="Timeout for each ros2 launch run.",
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
    map_generator_seed: float,
    log_path: Path,
    profile: SweepProfile,
) -> str:
    launch_args = {
        "enable_neural_monitor": "true",
        "neural_checkpoint_path": str(checkpoint),
        "use_neural_query_shadow": "false",
        "use_neural_safety_guard": "false",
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


def _mean_or_none(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def parse_metrics(
    profile: SweepProfile,
    map_generator_seed: float,
    exit_code: int,
    log_path: Path,
) -> SweepRunMetrics:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    cached_matches = list(CACHED_PATTERN.finditer(text))
    success_matches = list(SUCCESS_PATTERN.finditer(text))
    inactive_matches = list(INACTIVE_PATTERN.finditer(text))
    map_signature_match = MAP_SIGNATURE_PATTERN.search(text)
    success_0 = text.count("plan_success=0")
    success_1 = text.count("plan_success=1")
    success_total = success_0 + success_1

    cached_samples = [int(match.group(1)) for match in cached_matches]
    cached_penalties = [float(match.group(3)) for match in cached_matches]
    min_clearances = [float(match.group(3)) for match in success_matches]
    mean_clearances = [float(match.group(4)) for match in success_matches]

    return SweepRunMetrics(
        profile=profile.name,
        map_generator_seed=format_seed_value(map_generator_seed),
        map_signature=map_signature_match.group(1) if map_signature_match else None,
        map_point_count=int(map_signature_match.group(2)) if map_signature_match else None,
        exit_code=exit_code,
        timed_out=exit_code == 124,
        cached_count=len(cached_matches),
        inactive_count=len(inactive_matches),
        apply_count=text.count("Applying fresh direct-query neural guidance during rebound replan."),
        fail_count=text.count("Neural guidance attempt failed; source=direct_query"),
        success_count=len(success_matches),
        cached_avg_samples=_mean_or_none([float(value) for value in cached_samples]),
        cached_max_samples=max(cached_samples) if cached_samples else None,
        cached_mean_max_penalty=_mean_or_none(cached_penalties),
        success_mean_min_clearance=_mean_or_none(min_clearances),
        success_min_min_clearance=round(min(min_clearances), 4) if min_clearances else None,
        success_mean_clearance=_mean_or_none(mean_clearances),
        plan_success_0=success_0,
        plan_success_1=success_1,
        success_ratio=round(success_1 / success_total, 4) if success_total > 0 else None,
        log_path=str(log_path),
    )


def summarize_profile(metrics_list: list[SweepRunMetrics], profile_name: str) -> SweepProfileSummary:
    profile_metrics = [metrics for metrics in metrics_list if metrics.profile == profile_name]

    def _summary_mean(values: list[float | None]) -> float | None:
        numeric = [value for value in values if value is not None]
        return round(statistics.fmean(numeric), 4) if numeric else None

    success_ratios = [metrics.success_ratio for metrics in profile_metrics if metrics.success_ratio is not None]
    return SweepProfileSummary(
        profile=profile_name,
        num_runs=len(profile_metrics),
        distinct_map_signatures=len({m.map_signature for m in profile_metrics if m.map_signature is not None}),
        timed_out_runs=sum(1 for metrics in profile_metrics if metrics.timed_out),
        fail_total=sum(metrics.fail_count for metrics in profile_metrics),
        apply_total=sum(metrics.apply_count for metrics in profile_metrics),
        cached_total=sum(metrics.cached_count for metrics in profile_metrics),
        inactive_total=sum(metrics.inactive_count for metrics in profile_metrics),
        mean_success_ratio=_summary_mean(success_ratios),
        min_success_ratio=round(min(success_ratios), 4) if success_ratios else None,
        mean_cached_avg_samples=_summary_mean([metrics.cached_avg_samples for metrics in profile_metrics]),
        mean_cached_max_penalty=_summary_mean([metrics.cached_mean_max_penalty for metrics in profile_metrics]),
        mean_success_min_clearance=_summary_mean([metrics.success_mean_min_clearance for metrics in profile_metrics]),
    )


def rank_key(summary: SweepProfileSummary) -> tuple[int, int, int, float, int]:
    mean_success_ratio = summary.mean_success_ratio if summary.mean_success_ratio is not None else -1.0
    return (
        summary.fail_total,
        summary.timed_out_runs,
        -summary.apply_total,
        -mean_success_ratio,
        -summary.cached_total,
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
                f"cached={metrics.cached_count} apply={metrics.apply_count} fail={metrics.fail_count} "
                f"mean_min_clearance={metrics.success_mean_min_clearance} "
                f"map_signature={metrics.map_signature}"
            )

    profile_summaries = [summarize_profile(metrics_list, profile.name) for profile in profiles]
    best_profile = min(profile_summaries, key=rank_key).profile if profile_summaries else None

    summary = {
        "checkpoint": str(checkpoint),
        "timeout_sec": args.timeout_sec,
        "map_generator_seeds": [format_seed_value(seed) for seed in map_generator_seeds],
        "runs": [asdict(metrics) for metrics in metrics_list],
        "profile_summary": [asdict(profile_summary) for profile_summary in profile_summaries],
        "best_profile": best_profile,
    }

    summary_json_path = run_root / "summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_md_path = run_root / "summary.md"
    lines = [
        "# Direct Query Guidance Sweep",
        "",
        f"- checkpoint: `{checkpoint}`",
        f"- timeout_sec: `{args.timeout_sec}`",
        f"- map_generator_seeds: `{', '.join(summary['map_generator_seeds'])}`",
        f"- best_profile: `{best_profile}`",
        "",
        "## Profile Summary",
        "",
        "| profile | runs | distinct_maps | mean_success_ratio | fail_total | apply_total | cached_total | inactive_total | mean_cached_avg_samples | mean_cached_max_penalty | mean_success_min_clearance |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for profile_summary in sorted(profile_summaries, key=rank_key):
        lines.append(
            "| {profile} | {num_runs} | {distinct_map_signatures} | {mean_success_ratio} | {fail_total} | {apply_total} | "
            "{cached_total} | {inactive_total} | {mean_cached_avg_samples} | "
            "{mean_cached_max_penalty} | {mean_success_min_clearance} |".format(
                **asdict(profile_summary)
            )
        )

    lines.extend(
        [
            "",
            "## Per-Run Details",
            "",
            "| profile | seed | map_signature | map_points | success_ratio | cached | inactive | apply | fail | mean_min_clearance | min_min_clearance | log |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for metrics in sorted(metrics_list, key=lambda item: (item.profile, item.map_generator_seed)):
        lines.append(
            "| {profile} | {map_generator_seed} | {map_signature} | {map_point_count} | {success_ratio} | {cached_count} | {inactive_count} | "
            "{apply_count} | {fail_count} | {success_mean_min_clearance} | {success_min_min_clearance} | "
            "`{log_path}` |".format(**asdict(metrics))
        )
    summary_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[done] summary: {summary_json_path}")
    print(f"[done] markdown: {summary_md_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CHECKPOINT = (
    WORKSPACE_ROOT / "neural_field_ego" / "outputs" / "real_depth_v1_mixed_replay_grad_r4v2" / "best.pt"
)
DEFAULT_DIRECT_RUNTIME = (
    WORKSPACE_ROOT
    / "neural_field_ego"
    / "outputs"
    / "real_depth_v1_mixed_replay_grad_r4v2"
    / "query_runtime.pt"
)
DEFAULT_OUTPUT_ROOT = Path("/tmp/neural_primary_ablation")

PLAN_SUCCESS_0_PATTERN = re.compile(r"plan_success=0")
PLAN_SUCCESS_1_PATTERN = re.compile(r"plan_success=1")
SHADOW_SUCCESS_PATTERN = re.compile(
    r"Neural shadow query success\. traj_id=(-?\d+) points=(\d+) .* min_clearance=([-0-9.]+) "
    r"mean_clearance=([-0-9.]+) min_support=([-0-9.]+) mean_support=([-0-9.]+) "
    r"low_support_ratio=([-0-9.]+)"
)
EMERGENCY_STOP_PATTERN = re.compile(r"to EMERGENCY_STOP")
NEURAL_HOVER_PATTERN = re.compile(r"Neural-primary safety triggered hover")
SNAPSHOT_LOSS_PATTERN = re.compile(r"Neural-primary safety lost a fresh obstacle snapshot")
REPLAN_ABORT_PATTERN = re.compile(r"Neural-primary rebound replan aborted")
DIRECT_INACTIVE_PATTERN = re.compile(r"Direct-query neural guidance inactive")
DIRECT_TERM_PATTERN = re.compile(
    r"Direct neural obstacle term active\. samples=(\d+) min_distance=([-0-9.]+) mean_support=([-0-9.]+)"
)
SOLVER_ERROR_PATTERN = re.compile(r"Solver error\. Return = (-?\d+),")


@dataclass(frozen=True)
class AblationProfile:
    name: str
    launch_args: dict[str, str]


@dataclass
class AblationRunMetrics:
    profile: str
    map_generator_seed: str
    exit_code: int
    timed_out: bool
    plan_success_0: int
    plan_success_1: int
    success_ratio: float | None
    neural_shadow_success_count: int
    mean_shadow_min_clearance: float | None
    mean_shadow_mean_support: float | None
    mean_shadow_low_support_ratio: float | None
    emergency_stop_count: int
    neural_hover_count: int
    snapshot_loss_count: int
    direct_inactive_count: int
    direct_neural_term_count: int
    mean_direct_term_min_distance: float | None
    mean_direct_term_mean_support: float | None
    solver_error_count: int
    solver_error_rounding_count: int
    solver_error_xtol_count: int
    solver_error_max_linesearch_count: int
    solver_error_min_step_count: int
    replan_abort_count: int
    log_path: str


DEFAULT_PROFILES = [
    AblationProfile(
        name="classic_only",
        launch_args={
            "enable_neural_monitor": "false",
            "use_neural_optimizer_guidance": "false",
            "use_neural_safety_guard": "false",
        },
    ),
    AblationProfile(
        name="neural_primary_hover",
        launch_args={
            "enable_neural_monitor": "true",
            "use_neural_optimizer_guidance": "true",
            "use_neural_safety_guard": "false",
            "neural_direct_query_safe_margin": "0.30",
            "neural_query_shadow_timeout": "1.0",
            "neural_max_consecutive_plan_failures": "120",
        },
    ),
    AblationProfile(
        name="classic_shadow_neural_primary_hover",
        launch_args={
            "enable_neural_monitor": "false",
            "use_neural_optimizer_guidance": "true",
            "use_neural_safety_guard": "false",
            "use_classic_shadow_as_neural_oracle": "true",
            "neural_direct_query_safe_margin": "0.30",
            "neural_query_shadow_timeout": "1.0",
            "neural_max_consecutive_plan_failures": "120",
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal classic-vs-neural-primary online ablation.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Checkpoint used by neural_cost_monitor for neural-primary runs.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=60,
        help="Timeout for each launch run.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for logs and summaries.",
    )
    parser.add_argument(
        "--use-direct-neural-term",
        action="store_true",
        help="Enable the in-process direct neural obstacle term for neural-primary profiles.",
    )
    parser.add_argument(
        "--direct-runtime-artifact",
        type=Path,
        default=DEFAULT_DIRECT_RUNTIME,
        help="TorchScript query artifact used by the direct neural runtime.",
    )
    parser.add_argument(
        "--direct-neural-time-sample-scale",
        type=float,
        default=None,
        help="Override multiplier on direct neural trajectory time-sample density before max_samples.",
    )
    parser.add_argument(
        "--direct-neural-weight-scale",
        type=float,
        default=None,
        help="Override direct neural weight scale for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-reliability-penalty",
        type=float,
        default=None,
        help="Override direct neural reliability penalty for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-support-target",
        type=float,
        default=None,
        help="Override direct neural support target for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-support-gain",
        type=float,
        default=None,
        help="Override direct neural support gain for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-distance-gate",
        type=float,
        default=None,
        help="Override direct neural distance gate for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-distance-gate-scale",
        type=float,
        default=None,
        help="Override direct neural distance gate scale for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-gradient-cap",
        type=float,
        default=None,
        help="Override direct neural gradient cap for direct-term runs.",
    )
    parser.add_argument(
        "--direct-neural-error-soft-cap",
        type=float,
        default=None,
        help="Override soft cap on per-sample direct neural clearance error.",
    )
    parser.add_argument(
        "--direct-neural-trajectory-smoothing",
        type=float,
        default=None,
        help="Override trajectory-wise smoothing blend for direct neural sample weights.",
    )
    parser.add_argument(
        "--direct-neural-trajectory-weight-soft-cap",
        type=float,
        default=None,
        help="Override the soft cap on aggregate direct neural trajectory weight.",
    )
    parser.add_argument(
        "--direct-neural-tail-weight-scale",
        type=float,
        default=None,
        help="Override the smooth end-of-trajectory weight scale for direct neural sample weights.",
    )
    parser.add_argument(
        "--direct-neural-gradient-consistency-target",
        type=float,
        default=None,
        help="Override the local cosine-similarity target above which direct neural gradients keep full weight.",
    )
    parser.add_argument(
        "--direct-neural-gradient-consistency-min-scale",
        type=float,
        default=None,
        help="Override the minimum sample weight kept when local direct neural gradient consistency is poor.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-step-bound",
        type=float,
        default=None,
        help="Override the maximum control-point displacement per direct-term L-BFGS line-search step.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-mem-size",
        type=int,
        default=None,
        help="Override the L-BFGS history size for the direct-term rebound solver.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-g-epsilon",
        type=float,
        default=None,
        help="Override the gradient-norm termination threshold for the direct-term rebound L-BFGS solver.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-f-dec-coeff",
        type=float,
        default=None,
        help="Override the Wolfe sufficient decrease coefficient for the direct-term rebound L-BFGS line search.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-curvature-coeff",
        type=float,
        default=None,
        help="Override the Wolfe curvature coefficient for the direct-term rebound L-BFGS line search.",
    )
    parser.add_argument(
        "--direct-neural-lbfgs-max-linesearch",
        type=int,
        default=None,
        help="Override the maximum number of line-search evaluations for the direct-term rebound L-BFGS solver.",
    )
    parser.add_argument(
        "--direct-neural-solver-retry-scale",
        type=float,
        default=None,
        help="Override the extra direct-term activation multiplier used after retryable solver errors.",
    )
    parser.add_argument(
        "--direct-neural-solver-retry-attempts",
        type=int,
        default=None,
        help="Override the number of same-seed retry attempts after retryable direct-term solver errors.",
    )
    parser.add_argument(
        "--direct-neural-warmup-initial-scale",
        type=float,
        default=None,
        help="Override the direct neural obstacle term warmup start scale.",
    )
    parser.add_argument(
        "--direct-neural-warmup-iterations",
        type=int,
        default=None,
        help="Override the number of L-BFGS iterations used to ramp the direct neural obstacle term.",
    )
    parser.add_argument(
        "--direct-neural-restart-warmup-rounds",
        type=int,
        default=None,
        help="Override the number of rebound restart rounds used to ramp the direct neural warmup start scale.",
    )
    parser.add_argument(
        "--neural-support-uncertainty-penalty",
        type=float,
        default=None,
        help="Override neural-primary safety uncertainty penalty for low-support regions.",
    )
    parser.add_argument(
        "--neural-support-uncertainty-gain",
        type=float,
        default=None,
        help="Override neural-primary safety uncertainty gain for low-support regions.",
    )
    parser.add_argument(
        "--profile",
        action="append",
        choices=[profile.name for profile in DEFAULT_PROFILES],
        help="Optional subset of profiles to run.",
    )
    parser.add_argument(
        "--map-generator-seed",
        action="append",
        type=float,
        dest="map_generator_seeds",
        help="Map generator seed. Pass multiple times to evaluate multiple maps.",
    )
    return parser.parse_args()


def selected_profiles(names: list[str] | None) -> list[AblationProfile]:
    if not names:
        return DEFAULT_PROFILES
    wanted = set(names)
    return [profile for profile in DEFAULT_PROFILES if profile.name in wanted]


def selected_map_generator_seeds(seeds: list[float] | None) -> list[float]:
    if not seeds:
        return [1.0]
    return seeds


def format_seed_value(seed: float) -> str:
    if float(seed).is_integer():
        return str(int(seed))
    return f"{seed:g}"


def format_float_launch_value(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def build_launch_command(
    checkpoint: Path,
    direct_runtime_artifact: Path,
    timeout_sec: int,
    map_generator_seed: float,
    log_path: Path,
    profile: AblationProfile,
    use_direct_neural_term: bool,
    direct_neural_time_sample_scale: float | None,
    direct_neural_weight_scale: float | None,
    direct_neural_reliability_penalty: float | None,
    direct_neural_support_target: float | None,
    direct_neural_support_gain: float | None,
    direct_neural_distance_gate: float | None,
    direct_neural_distance_gate_scale: float | None,
    direct_neural_error_soft_cap: float | None,
    direct_neural_gradient_cap: float | None,
    direct_neural_trajectory_smoothing: float | None,
    direct_neural_trajectory_weight_soft_cap: float | None,
    direct_neural_tail_weight_scale: float | None,
    direct_neural_gradient_consistency_target: float | None,
    direct_neural_gradient_consistency_min_scale: float | None,
    direct_neural_lbfgs_step_bound: float | None,
    direct_neural_lbfgs_mem_size: int | None,
    direct_neural_lbfgs_g_epsilon: float | None,
    direct_neural_lbfgs_f_dec_coeff: float | None,
    direct_neural_lbfgs_curvature_coeff: float | None,
    direct_neural_lbfgs_max_linesearch: int | None,
    direct_neural_solver_retry_scale: float | None,
    direct_neural_solver_retry_attempts: int | None,
    direct_neural_warmup_initial_scale: float | None,
    direct_neural_warmup_iterations: int | None,
    direct_neural_restart_warmup_rounds: int | None,
    neural_support_uncertainty_penalty: float | None,
    neural_support_uncertainty_gain: float | None,
) -> str:
    launch_args = {
        "map_generator_seed": format_seed_value(map_generator_seed),
        "launch_rviz": "false",
    }
    launch_args.update(profile.launch_args)
    if profile.launch_args.get("enable_neural_monitor") == "true":
        launch_args["neural_checkpoint_path"] = str(checkpoint)
    if use_direct_neural_term and profile.launch_args.get("use_neural_optimizer_guidance") == "true":
        launch_args["use_direct_neural_obstacle_term"] = "true"
        launch_args["direct_neural_runtime_backend"] = "torchscript_query"
        launch_args["direct_neural_checkpoint_path"] = str(direct_runtime_artifact)
        if direct_neural_time_sample_scale is not None:
            launch_args["direct_neural_time_sample_scale"] = format_float_launch_value(
                direct_neural_time_sample_scale
            )
        if direct_neural_weight_scale is not None:
            launch_args["direct_neural_weight_scale"] = format_float_launch_value(
                direct_neural_weight_scale
            )
        if direct_neural_reliability_penalty is not None:
            launch_args["direct_neural_reliability_penalty"] = format_float_launch_value(
                direct_neural_reliability_penalty
            )
        if direct_neural_support_target is not None:
            launch_args["direct_neural_support_target"] = format_float_launch_value(
                direct_neural_support_target
            )
        if direct_neural_support_gain is not None:
            launch_args["direct_neural_support_gain"] = format_float_launch_value(
                direct_neural_support_gain
            )
        if direct_neural_distance_gate is not None:
            launch_args["direct_neural_distance_gate"] = format_float_launch_value(
                direct_neural_distance_gate
            )
        if direct_neural_distance_gate_scale is not None:
            launch_args["direct_neural_distance_gate_scale"] = format_float_launch_value(
                direct_neural_distance_gate_scale
            )
        if direct_neural_error_soft_cap is not None:
            launch_args["direct_neural_error_soft_cap"] = format_float_launch_value(
                direct_neural_error_soft_cap
            )
        if direct_neural_gradient_cap is not None:
            launch_args["direct_neural_gradient_cap"] = format_float_launch_value(
                direct_neural_gradient_cap
            )
        if direct_neural_trajectory_smoothing is not None:
            launch_args["direct_neural_trajectory_smoothing"] = format_float_launch_value(
                direct_neural_trajectory_smoothing
            )
        if direct_neural_trajectory_weight_soft_cap is not None:
            launch_args["direct_neural_trajectory_weight_soft_cap"] = format_float_launch_value(
                direct_neural_trajectory_weight_soft_cap
            )
        if direct_neural_tail_weight_scale is not None:
            launch_args["direct_neural_tail_weight_scale"] = format_float_launch_value(
                direct_neural_tail_weight_scale
            )
        if direct_neural_gradient_consistency_target is not None:
            launch_args["direct_neural_gradient_consistency_target"] = format_float_launch_value(
                direct_neural_gradient_consistency_target
            )
        if direct_neural_gradient_consistency_min_scale is not None:
            launch_args["direct_neural_gradient_consistency_min_scale"] = format_float_launch_value(
                direct_neural_gradient_consistency_min_scale
            )
        if direct_neural_lbfgs_step_bound is not None:
            launch_args["direct_neural_lbfgs_step_bound"] = format_float_launch_value(
                direct_neural_lbfgs_step_bound
            )
        if direct_neural_lbfgs_mem_size is not None:
            launch_args["direct_neural_lbfgs_mem_size"] = str(direct_neural_lbfgs_mem_size)
        if direct_neural_lbfgs_g_epsilon is not None:
            launch_args["direct_neural_lbfgs_g_epsilon"] = format_float_launch_value(
                direct_neural_lbfgs_g_epsilon
            )
        if direct_neural_lbfgs_f_dec_coeff is not None:
            launch_args["direct_neural_lbfgs_f_dec_coeff"] = format_float_launch_value(
                direct_neural_lbfgs_f_dec_coeff
            )
        if direct_neural_lbfgs_curvature_coeff is not None:
            launch_args["direct_neural_lbfgs_curvature_coeff"] = format_float_launch_value(
                direct_neural_lbfgs_curvature_coeff
            )
        if direct_neural_lbfgs_max_linesearch is not None:
            launch_args["direct_neural_lbfgs_max_linesearch"] = str(direct_neural_lbfgs_max_linesearch)
        if direct_neural_solver_retry_scale is not None:
            launch_args["direct_neural_solver_retry_scale"] = format_float_launch_value(
                direct_neural_solver_retry_scale
            )
        if direct_neural_solver_retry_attempts is not None:
            launch_args["direct_neural_solver_retry_attempts"] = str(direct_neural_solver_retry_attempts)
        if direct_neural_warmup_initial_scale is not None:
            launch_args["direct_neural_warmup_initial_scale"] = format_float_launch_value(
                direct_neural_warmup_initial_scale
            )
        if direct_neural_warmup_iterations is not None:
            launch_args["direct_neural_warmup_iterations"] = str(direct_neural_warmup_iterations)
        if direct_neural_restart_warmup_rounds is not None:
            launch_args["direct_neural_restart_warmup_rounds"] = str(
                direct_neural_restart_warmup_rounds
            )
        if neural_support_uncertainty_penalty is not None:
            launch_args["neural_support_uncertainty_penalty"] = format_float_launch_value(
                neural_support_uncertainty_penalty
            )
        if neural_support_uncertainty_gain is not None:
            launch_args["neural_support_uncertainty_gain"] = format_float_launch_value(
                neural_support_uncertainty_gain
            )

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


def parse_metrics(profile: AblationProfile, map_generator_seed: float, exit_code: int, log_path: Path) -> AblationRunMetrics:
    text = log_path.read_text(errors="ignore") if log_path.exists() else ""
    plan_success_0 = len(PLAN_SUCCESS_0_PATTERN.findall(text))
    plan_success_1 = len(PLAN_SUCCESS_1_PATTERN.findall(text))
    success_total = plan_success_0 + plan_success_1
    shadow_matches = list(SHADOW_SUCCESS_PATTERN.finditer(text))
    shadow_min_clearances = [float(match.group(3)) for match in shadow_matches]
    shadow_mean_supports = [float(match.group(6)) for match in shadow_matches]
    shadow_low_support_ratios = [float(match.group(7)) for match in shadow_matches]
    direct_term_matches = list(DIRECT_TERM_PATTERN.finditer(text))
    direct_term_min_distances = [float(match.group(2)) for match in direct_term_matches]
    direct_term_mean_supports = [float(match.group(3)) for match in direct_term_matches]
    solver_error_codes = [int(match.group(1)) for match in SOLVER_ERROR_PATTERN.finditer(text)]

    return AblationRunMetrics(
        profile=profile.name,
        map_generator_seed=format_seed_value(map_generator_seed),
        exit_code=exit_code,
        timed_out=exit_code == 124,
        plan_success_0=plan_success_0,
        plan_success_1=plan_success_1,
        success_ratio=round(plan_success_1 / success_total, 4) if success_total > 0 else None,
        neural_shadow_success_count=len(shadow_matches),
        mean_shadow_min_clearance=_mean_or_none(shadow_min_clearances),
        mean_shadow_mean_support=_mean_or_none(shadow_mean_supports),
        mean_shadow_low_support_ratio=_mean_or_none(shadow_low_support_ratios),
        emergency_stop_count=len(EMERGENCY_STOP_PATTERN.findall(text)),
        neural_hover_count=len(NEURAL_HOVER_PATTERN.findall(text)),
        snapshot_loss_count=len(SNAPSHOT_LOSS_PATTERN.findall(text)),
        direct_inactive_count=len(DIRECT_INACTIVE_PATTERN.findall(text)),
        direct_neural_term_count=len(direct_term_matches),
        mean_direct_term_min_distance=_mean_or_none(direct_term_min_distances),
        mean_direct_term_mean_support=_mean_or_none(direct_term_mean_supports),
        solver_error_count=len(solver_error_codes),
        solver_error_rounding_count=solver_error_codes.count(-1008),
        solver_error_xtol_count=solver_error_codes.count(-1003),
        solver_error_max_linesearch_count=solver_error_codes.count(-1005),
        solver_error_min_step_count=solver_error_codes.count(-1007),
        replan_abort_count=len(REPLAN_ABORT_PATTERN.findall(text)),
        log_path=str(log_path),
    )


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    direct_runtime_artifact = args.direct_runtime_artifact.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    profiles = selected_profiles(args.profile)
    seeds = selected_map_generator_seeds(args.map_generator_seeds)

    if any(profile.launch_args.get("enable_neural_monitor") == "true" for profile in profiles):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if args.use_direct_neural_term and not direct_runtime_artifact.is_file():
        raise FileNotFoundError(f"direct runtime artifact not found: {direct_runtime_artifact}")

    results: list[AblationRunMetrics] = []
    for profile in profiles:
        for seed in seeds:
            seed_label = format_seed_value(seed).replace("-", "m").replace(".", "p")
            log_path = output_root / f"{profile.name}__seed_{seed_label}.log"
            command = build_launch_command(
                checkpoint,
                direct_runtime_artifact,
                args.timeout_sec,
                seed,
                log_path,
                profile,
                args.use_direct_neural_term,
                args.direct_neural_time_sample_scale,
                args.direct_neural_weight_scale,
                args.direct_neural_reliability_penalty,
                args.direct_neural_support_target,
                args.direct_neural_support_gain,
                args.direct_neural_distance_gate,
                args.direct_neural_distance_gate_scale,
                args.direct_neural_error_soft_cap,
                args.direct_neural_gradient_cap,
                args.direct_neural_trajectory_smoothing,
                args.direct_neural_trajectory_weight_soft_cap,
                args.direct_neural_tail_weight_scale,
                args.direct_neural_gradient_consistency_target,
                args.direct_neural_gradient_consistency_min_scale,
                args.direct_neural_lbfgs_step_bound,
                args.direct_neural_lbfgs_mem_size,
                args.direct_neural_lbfgs_g_epsilon,
                args.direct_neural_lbfgs_f_dec_coeff,
                args.direct_neural_lbfgs_curvature_coeff,
                args.direct_neural_lbfgs_max_linesearch,
                args.direct_neural_solver_retry_scale,
                args.direct_neural_solver_retry_attempts,
                args.direct_neural_warmup_initial_scale,
                args.direct_neural_warmup_iterations,
                args.direct_neural_restart_warmup_rounds,
                args.neural_support_uncertainty_penalty,
                args.neural_support_uncertainty_gain,
            )
            completed = subprocess.run(command, shell=True, executable="/bin/bash")
            metrics = parse_metrics(profile, seed, completed.returncode, log_path)
            results.append(metrics)
            print(json.dumps(asdict(metrics), ensure_ascii=False))

    summary = {
        "checkpoint": str(checkpoint),
        "direct_runtime_artifact": str(direct_runtime_artifact),
        "use_direct_neural_term": args.use_direct_neural_term,
        "timeout_sec": args.timeout_sec,
        "direct_neural_time_sample_scale": args.direct_neural_time_sample_scale,
        "direct_neural_weight_scale": args.direct_neural_weight_scale,
        "direct_neural_reliability_penalty": args.direct_neural_reliability_penalty,
        "direct_neural_support_target": args.direct_neural_support_target,
        "direct_neural_support_gain": args.direct_neural_support_gain,
        "direct_neural_distance_gate": args.direct_neural_distance_gate,
        "direct_neural_distance_gate_scale": args.direct_neural_distance_gate_scale,
        "direct_neural_error_soft_cap": args.direct_neural_error_soft_cap,
        "direct_neural_gradient_cap": args.direct_neural_gradient_cap,
        "direct_neural_trajectory_smoothing": args.direct_neural_trajectory_smoothing,
        "direct_neural_trajectory_weight_soft_cap": args.direct_neural_trajectory_weight_soft_cap,
        "direct_neural_tail_weight_scale": args.direct_neural_tail_weight_scale,
        "direct_neural_gradient_consistency_target": args.direct_neural_gradient_consistency_target,
        "direct_neural_gradient_consistency_min_scale": args.direct_neural_gradient_consistency_min_scale,
        "direct_neural_lbfgs_step_bound": args.direct_neural_lbfgs_step_bound,
        "direct_neural_lbfgs_mem_size": args.direct_neural_lbfgs_mem_size,
        "direct_neural_lbfgs_g_epsilon": args.direct_neural_lbfgs_g_epsilon,
        "direct_neural_lbfgs_f_dec_coeff": args.direct_neural_lbfgs_f_dec_coeff,
        "direct_neural_lbfgs_curvature_coeff": args.direct_neural_lbfgs_curvature_coeff,
        "direct_neural_lbfgs_max_linesearch": args.direct_neural_lbfgs_max_linesearch,
        "direct_neural_solver_retry_scale": args.direct_neural_solver_retry_scale,
        "direct_neural_solver_retry_attempts": args.direct_neural_solver_retry_attempts,
        "direct_neural_warmup_initial_scale": args.direct_neural_warmup_initial_scale,
        "direct_neural_warmup_iterations": args.direct_neural_warmup_iterations,
        "direct_neural_restart_warmup_rounds": args.direct_neural_restart_warmup_rounds,
        "neural_support_uncertainty_penalty": args.neural_support_uncertainty_penalty,
        "neural_support_uncertainty_gain": args.neural_support_uncertainty_gain,
        "results": [asdict(metrics) for metrics in results],
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"saved summary to {summary_path}")


if __name__ == "__main__":
    main()

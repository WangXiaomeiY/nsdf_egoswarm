import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_NEURAL_CHECKPOINT = str(
    WORKSPACE_ROOT / "neural_field_ego" / "outputs" / "real_depth_v1_mixed_replay_grad_r4v2" / "best.pt"
)
DEFAULT_NEURAL_CONFIG = str(WORKSPACE_ROOT / "neural_field_ego" / "configs" / "train_replacement_field_real.yaml")
DEFAULT_DIRECT_NEURAL_RUNTIME = str(
    WORKSPACE_ROOT
    / "neural_field_ego"
    / "outputs"
    / "real_depth_v1_mixed_replay_grad_r4v2"
    / "query_runtime.pt"
)


def generate_launch_description():
    drone_id = LaunchConfiguration("drone_id", default="0")
    use_mockamap = LaunchConfiguration("use_mockamap", default="false")
    map_generator_seed = LaunchConfiguration("map_generator_seed", default="1")
    mockamap_seed = LaunchConfiguration("mockamap_seed", default="127")
    use_dynamic = LaunchConfiguration("use_dynamic", default="false")
    local_sensing_executable = LaunchConfiguration("local_sensing_executable", default="pointcloud_render_node")
    use_neural_safety_guard = LaunchConfiguration("use_neural_safety_guard", default="false")
    use_neural_optimizer_guidance = LaunchConfiguration("use_neural_optimizer_guidance", default="false")
    use_direct_neural_obstacle_term = LaunchConfiguration("use_direct_neural_obstacle_term", default="false")
    use_neural_query_shadow = LaunchConfiguration("use_neural_query_shadow", default="false")
    use_neural_direct_query_guidance = LaunchConfiguration("use_neural_direct_query_guidance", default="false")
    use_classic_shadow_as_neural_oracle = LaunchConfiguration("use_classic_shadow_as_neural_oracle", default="false")
    use_indexed_neural_guidance = LaunchConfiguration("use_indexed_neural_guidance", default="true")
    indexed_neural_guidance_weight_scale = LaunchConfiguration("indexed_neural_guidance_weight_scale", default="0.35")
    indexed_guidance_max_alignment_distance = LaunchConfiguration("indexed_guidance_max_alignment_distance", default="0.3")
    indexed_guidance_min_penalty = LaunchConfiguration("indexed_guidance_min_penalty", default="0.03")
    indexed_guidance_max_distance_gap = LaunchConfiguration("indexed_guidance_max_distance_gap", default="0.2")
    neural_safety_cost_threshold = LaunchConfiguration("neural_safety_cost_threshold", default="0.1")
    neural_safety_timeout = LaunchConfiguration("neural_safety_timeout", default="0.5")
    neural_safety_replan_cooldown = LaunchConfiguration("neural_safety_replan_cooldown", default="0.5")
    neural_optimizer_guidance_timeout = LaunchConfiguration("neural_optimizer_guidance_timeout", default="0.5")
    neural_query_shadow_timeout = LaunchConfiguration("neural_query_shadow_timeout", default="0.2")
    neural_direct_query_safe_margin = LaunchConfiguration("neural_direct_query_safe_margin", default="0.28")
    neural_direct_query_weight_scale = LaunchConfiguration("neural_direct_query_weight_scale", default="0.35")
    lambda_neural_guidance = LaunchConfiguration("lambda_neural_guidance", default="0.03")
    neural_direct_query_sample_dt = LaunchConfiguration("neural_direct_query_sample_dt", default="0.05")
    neural_direct_query_max_query_points = LaunchConfiguration("neural_direct_query_max_query_points", default="48")
    neural_direct_query_envelope_radius = LaunchConfiguration("neural_direct_query_envelope_radius", default="0.35")
    neural_guidance_max_sample_distance = LaunchConfiguration("neural_guidance_max_sample_distance", default="0.6")
    neural_guidance_min_penalty = LaunchConfiguration("neural_guidance_min_penalty", default="1.0e-2")
    neural_guidance_penalty_cap = LaunchConfiguration("neural_guidance_penalty_cap", default="0.03")
    neural_guidance_softness = LaunchConfiguration("neural_guidance_softness", default="0.15")
    neural_guidance_query_distance_scale = LaunchConfiguration("neural_guidance_query_distance_scale", default="0.35")
    neural_guidance_max_dist_err = LaunchConfiguration("neural_guidance_max_dist_err", default="0.35")
    neural_obstacle_clearance = LaunchConfiguration("neural_obstacle_clearance", default="0.2")
    direct_neural_runtime_backend = LaunchConfiguration("direct_neural_runtime_backend", default="none")
    direct_neural_checkpoint_path = LaunchConfiguration("direct_neural_checkpoint_path", default=DEFAULT_DIRECT_NEURAL_RUNTIME)
    direct_neural_query_dt = LaunchConfiguration("direct_neural_query_dt", default="0.08")
    direct_neural_max_samples = LaunchConfiguration("direct_neural_max_samples", default="48")
    direct_neural_time_sample_scale = LaunchConfiguration("direct_neural_time_sample_scale", default="1.0")
    direct_neural_weight_scale = LaunchConfiguration("direct_neural_weight_scale", default="0.4")
    direct_neural_reliability_penalty = LaunchConfiguration("direct_neural_reliability_penalty", default="0.7")
    direct_neural_support_target = LaunchConfiguration("direct_neural_support_target", default="0.6")
    direct_neural_support_gain = LaunchConfiguration("direct_neural_support_gain", default="8.0")
    direct_neural_distance_gate = LaunchConfiguration("direct_neural_distance_gate", default="0.8")
    direct_neural_distance_gate_scale = LaunchConfiguration("direct_neural_distance_gate_scale", default="0.12")
    direct_neural_error_soft_cap = LaunchConfiguration("direct_neural_error_soft_cap", default="0.3")
    direct_neural_gradient_cap = LaunchConfiguration("direct_neural_gradient_cap", default="0.6")
    direct_neural_trajectory_smoothing = LaunchConfiguration("direct_neural_trajectory_smoothing", default="0.5")
    direct_neural_trajectory_weight_soft_cap = LaunchConfiguration("direct_neural_trajectory_weight_soft_cap", default="0.0")
    direct_neural_tail_weight_scale = LaunchConfiguration("direct_neural_tail_weight_scale", default="1.0")
    direct_neural_gradient_consistency_target = LaunchConfiguration("direct_neural_gradient_consistency_target", default="0.0")
    direct_neural_gradient_consistency_min_scale = LaunchConfiguration("direct_neural_gradient_consistency_min_scale", default="1.0")
    direct_neural_lbfgs_step_bound = LaunchConfiguration("direct_neural_lbfgs_step_bound", default="0.0")
    direct_neural_lbfgs_mem_size = LaunchConfiguration("direct_neural_lbfgs_mem_size", default="16")
    direct_neural_lbfgs_g_epsilon = LaunchConfiguration("direct_neural_lbfgs_g_epsilon", default="0.01")
    direct_neural_lbfgs_f_dec_coeff = LaunchConfiguration("direct_neural_lbfgs_f_dec_coeff", default="0.0001")
    direct_neural_lbfgs_curvature_coeff = LaunchConfiguration("direct_neural_lbfgs_curvature_coeff", default="0.7")
    direct_neural_lbfgs_max_linesearch = LaunchConfiguration("direct_neural_lbfgs_max_linesearch", default="80")
    direct_neural_solver_retry_scale = LaunchConfiguration("direct_neural_solver_retry_scale", default="0.5")
    direct_neural_solver_retry_attempts = LaunchConfiguration("direct_neural_solver_retry_attempts", default="0")
    direct_neural_warmup_initial_scale = LaunchConfiguration("direct_neural_warmup_initial_scale", default="0.7")
    direct_neural_warmup_iterations = LaunchConfiguration("direct_neural_warmup_iterations", default="4")
    direct_neural_restart_warmup_rounds = LaunchConfiguration("direct_neural_restart_warmup_rounds", default="1")
    neural_support_uncertainty_penalty = LaunchConfiguration("neural_support_uncertainty_penalty", default="0.10")
    neural_support_uncertainty_gain = LaunchConfiguration("neural_support_uncertainty_gain", default="6.0")
    enable_data_recording = LaunchConfiguration("enable_data_recording", default="false")
    record_output_root = LaunchConfiguration("record_output_root", default="/tmp/lf_dataset")
    record_run_name = LaunchConfiguration("record_run_name", default="run1")
    record_max_frames = LaunchConfiguration("record_max_frames", default="800")
    record_require_depth = LaunchConfiguration("record_require_depth", default="true")
    record_require_plan_success = LaunchConfiguration("record_require_plan_success", default="true")
    record_save_every_n_frames = LaunchConfiguration("record_save_every_n_frames", default="3")
    enable_neural_monitor = LaunchConfiguration("enable_neural_monitor", default="false")
    neural_checkpoint_path = LaunchConfiguration("neural_checkpoint_path", default=DEFAULT_NEURAL_CHECKPOINT)
    neural_config_path = LaunchConfiguration("neural_config_path", default=DEFAULT_NEURAL_CONFIG)
    neural_safe_margin = LaunchConfiguration("neural_safe_margin", default="0.4")
    neural_max_cloud_points = LaunchConfiguration("neural_max_cloud_points", default="6000")
    neural_path_stride = LaunchConfiguration("neural_path_stride", default="1")
    neural_gradient_scale = LaunchConfiguration("neural_gradient_scale", default="0.85")
    neural_optimizer_query_wait_sec = LaunchConfiguration("neural_optimizer_query_wait_sec", default="0.75")
    neural_max_guidance_samples = LaunchConfiguration("neural_max_guidance_samples", default="12")
    neural_guidance_support_radius = LaunchConfiguration("neural_guidance_support_radius", default="0.55")
    neural_guidance_min_index_separation = LaunchConfiguration(
        "neural_guidance_min_index_separation", default="2"
    )
    launch_rviz = LaunchConfiguration("launch_rviz", default="false")
    rviz_config = LaunchConfiguration(
        "rviz_config",
        default=os.path.join(get_package_share_directory("learning_frontend"), "config", "neural_ego.rviz"),
    )
    neural_guidance_publish_penalty_floor = LaunchConfiguration(
        "neural_guidance_publish_penalty_floor", default="1e-6"
    )

    ego_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ego_planner"), "launch", "single_run_in_sim.launch.py")
        ),
        launch_arguments={
            "drone_id": drone_id,
            "use_mockamap": use_mockamap,
            "map_generator_seed": map_generator_seed,
            "mockamap_seed": mockamap_seed,
            "use_dynamic": use_dynamic,
            "local_sensing_executable": local_sensing_executable,
            "use_neural_safety_guard": use_neural_safety_guard,
            "use_neural_optimizer_guidance": use_neural_optimizer_guidance,
            "use_direct_neural_obstacle_term": use_direct_neural_obstacle_term,
            "use_neural_query_shadow": use_neural_query_shadow,
            "use_neural_direct_query_guidance": use_neural_direct_query_guidance,
            "use_classic_shadow_as_neural_oracle": use_classic_shadow_as_neural_oracle,
            "use_indexed_neural_guidance": use_indexed_neural_guidance,
            "indexed_neural_guidance_weight_scale": indexed_neural_guidance_weight_scale,
            "indexed_guidance_max_alignment_distance": indexed_guidance_max_alignment_distance,
            "indexed_guidance_min_penalty": indexed_guidance_min_penalty,
            "indexed_guidance_max_distance_gap": indexed_guidance_max_distance_gap,
            "neural_safety_cost_threshold": neural_safety_cost_threshold,
            "neural_safety_timeout": neural_safety_timeout,
            "neural_safety_replan_cooldown": neural_safety_replan_cooldown,
            "neural_optimizer_guidance_timeout": neural_optimizer_guidance_timeout,
            "neural_query_shadow_timeout": neural_query_shadow_timeout,
            "neural_direct_query_safe_margin": neural_direct_query_safe_margin,
            "neural_direct_query_weight_scale": neural_direct_query_weight_scale,
            "lambda_neural_guidance": lambda_neural_guidance,
            "neural_direct_query_sample_dt": neural_direct_query_sample_dt,
            "neural_direct_query_max_query_points": neural_direct_query_max_query_points,
            "neural_direct_query_envelope_radius": neural_direct_query_envelope_radius,
            "neural_guidance_max_sample_distance": neural_guidance_max_sample_distance,
            "neural_guidance_min_penalty": neural_guidance_min_penalty,
            "neural_guidance_penalty_cap": neural_guidance_penalty_cap,
            "neural_guidance_softness": neural_guidance_softness,
            "neural_guidance_query_distance_scale": neural_guidance_query_distance_scale,
            "neural_guidance_max_dist_err": neural_guidance_max_dist_err,
            "neural_obstacle_clearance": neural_obstacle_clearance,
            "direct_neural_runtime_backend": direct_neural_runtime_backend,
            "direct_neural_checkpoint_path": direct_neural_checkpoint_path,
            "direct_neural_query_dt": direct_neural_query_dt,
            "direct_neural_max_samples": direct_neural_max_samples,
            "direct_neural_time_sample_scale": direct_neural_time_sample_scale,
            "direct_neural_weight_scale": direct_neural_weight_scale,
            "direct_neural_reliability_penalty": direct_neural_reliability_penalty,
            "direct_neural_support_target": direct_neural_support_target,
            "direct_neural_support_gain": direct_neural_support_gain,
            "direct_neural_distance_gate": direct_neural_distance_gate,
            "direct_neural_distance_gate_scale": direct_neural_distance_gate_scale,
            "direct_neural_error_soft_cap": direct_neural_error_soft_cap,
            "direct_neural_gradient_cap": direct_neural_gradient_cap,
            "direct_neural_trajectory_smoothing": direct_neural_trajectory_smoothing,
            "direct_neural_trajectory_weight_soft_cap": direct_neural_trajectory_weight_soft_cap,
            "direct_neural_tail_weight_scale": direct_neural_tail_weight_scale,
            "direct_neural_gradient_consistency_target": direct_neural_gradient_consistency_target,
            "direct_neural_gradient_consistency_min_scale": direct_neural_gradient_consistency_min_scale,
            "direct_neural_lbfgs_step_bound": direct_neural_lbfgs_step_bound,
            "direct_neural_lbfgs_mem_size": direct_neural_lbfgs_mem_size,
            "direct_neural_lbfgs_g_epsilon": direct_neural_lbfgs_g_epsilon,
            "direct_neural_lbfgs_f_dec_coeff": direct_neural_lbfgs_f_dec_coeff,
            "direct_neural_lbfgs_curvature_coeff": direct_neural_lbfgs_curvature_coeff,
            "direct_neural_lbfgs_max_linesearch": direct_neural_lbfgs_max_linesearch,
            "direct_neural_solver_retry_scale": direct_neural_solver_retry_scale,
            "direct_neural_solver_retry_attempts": direct_neural_solver_retry_attempts,
            "direct_neural_warmup_initial_scale": direct_neural_warmup_initial_scale,
            "direct_neural_warmup_iterations": direct_neural_warmup_iterations,
            "direct_neural_restart_warmup_rounds": direct_neural_restart_warmup_rounds,
            "neural_support_uncertainty_penalty": neural_support_uncertainty_penalty,
            "neural_support_uncertainty_gain": neural_support_uncertainty_gain,
        }.items(),
    )

    frontend_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("learning_frontend"), "launch", "dummy_learning_frontend.launch.py")
        ),
        launch_arguments={
            "drone_id": drone_id,
            "enable_data_recording": enable_data_recording,
            "record_output_root": record_output_root,
            "record_run_name": record_run_name,
            "record_max_frames": record_max_frames,
            "record_require_depth": record_require_depth,
            "record_require_plan_success": record_require_plan_success,
            "record_save_every_n_frames": record_save_every_n_frames,
            "enable_neural_monitor": enable_neural_monitor,
            "neural_checkpoint_path": neural_checkpoint_path,
            "neural_config_path": neural_config_path,
            "neural_safe_margin": neural_safe_margin,
            "neural_max_cloud_points": neural_max_cloud_points,
            "neural_path_stride": neural_path_stride,
            "neural_gradient_scale": neural_gradient_scale,
            "neural_optimizer_query_wait_sec": neural_optimizer_query_wait_sec,
            "neural_max_guidance_samples": neural_max_guidance_samples,
            "neural_guidance_publish_penalty_floor": neural_guidance_publish_penalty_floor,
            "neural_guidance_support_radius": neural_guidance_support_radius,
            "neural_guidance_min_index_separation": neural_guidance_min_index_separation,
        }.items(),
    )

    rviz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("learning_frontend"), "launch", "neural_rviz.launch.py")
        ),
        launch_arguments={
            "drone_id": drone_id,
            "rviz_config": rviz_config,
        }.items(),
        condition=IfCondition(launch_rviz),
    )

    ld = LaunchDescription()
    ld.add_action(DeclareLaunchArgument("drone_id", default_value=drone_id))
    ld.add_action(DeclareLaunchArgument("use_mockamap", default_value=use_mockamap))
    ld.add_action(DeclareLaunchArgument("map_generator_seed", default_value=map_generator_seed))
    ld.add_action(DeclareLaunchArgument("mockamap_seed", default_value=mockamap_seed))
    ld.add_action(DeclareLaunchArgument("use_dynamic", default_value=use_dynamic))
    ld.add_action(DeclareLaunchArgument("local_sensing_executable", default_value=local_sensing_executable))
    ld.add_action(DeclareLaunchArgument("use_neural_safety_guard", default_value=use_neural_safety_guard))
    ld.add_action(DeclareLaunchArgument("use_neural_optimizer_guidance", default_value=use_neural_optimizer_guidance))
    ld.add_action(DeclareLaunchArgument("use_direct_neural_obstacle_term", default_value=use_direct_neural_obstacle_term))
    ld.add_action(DeclareLaunchArgument("use_neural_query_shadow", default_value=use_neural_query_shadow))
    ld.add_action(DeclareLaunchArgument("use_neural_direct_query_guidance", default_value=use_neural_direct_query_guidance))
    ld.add_action(DeclareLaunchArgument("use_classic_shadow_as_neural_oracle", default_value=use_classic_shadow_as_neural_oracle))
    ld.add_action(DeclareLaunchArgument("use_indexed_neural_guidance", default_value=use_indexed_neural_guidance))
    ld.add_action(
        DeclareLaunchArgument(
            "indexed_neural_guidance_weight_scale",
            default_value=indexed_neural_guidance_weight_scale,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "indexed_guidance_max_alignment_distance",
            default_value=indexed_guidance_max_alignment_distance,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "indexed_guidance_min_penalty",
            default_value=indexed_guidance_min_penalty,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "indexed_guidance_max_distance_gap",
            default_value=indexed_guidance_max_distance_gap,
        )
    )
    ld.add_action(DeclareLaunchArgument("neural_safety_cost_threshold", default_value=neural_safety_cost_threshold))
    ld.add_action(DeclareLaunchArgument("neural_safety_timeout", default_value=neural_safety_timeout))
    ld.add_action(DeclareLaunchArgument("neural_safety_replan_cooldown", default_value=neural_safety_replan_cooldown))
    ld.add_action(DeclareLaunchArgument("neural_optimizer_guidance_timeout", default_value=neural_optimizer_guidance_timeout))
    ld.add_action(DeclareLaunchArgument("neural_query_shadow_timeout", default_value=neural_query_shadow_timeout))
    ld.add_action(DeclareLaunchArgument("neural_direct_query_safe_margin", default_value=neural_direct_query_safe_margin))
    ld.add_action(DeclareLaunchArgument("neural_direct_query_weight_scale", default_value=neural_direct_query_weight_scale))
    ld.add_action(DeclareLaunchArgument("lambda_neural_guidance", default_value=lambda_neural_guidance))
    ld.add_action(DeclareLaunchArgument("neural_direct_query_sample_dt", default_value=neural_direct_query_sample_dt))
    ld.add_action(DeclareLaunchArgument("neural_direct_query_max_query_points", default_value=neural_direct_query_max_query_points))
    ld.add_action(DeclareLaunchArgument("neural_direct_query_envelope_radius", default_value=neural_direct_query_envelope_radius))
    ld.add_action(DeclareLaunchArgument("neural_guidance_max_sample_distance", default_value=neural_guidance_max_sample_distance))
    ld.add_action(DeclareLaunchArgument("neural_guidance_min_penalty", default_value=neural_guidance_min_penalty))
    ld.add_action(DeclareLaunchArgument("neural_guidance_penalty_cap", default_value=neural_guidance_penalty_cap))
    ld.add_action(DeclareLaunchArgument("neural_guidance_softness", default_value=neural_guidance_softness))
    ld.add_action(DeclareLaunchArgument("neural_guidance_query_distance_scale", default_value=neural_guidance_query_distance_scale))
    ld.add_action(DeclareLaunchArgument("neural_guidance_max_dist_err", default_value=neural_guidance_max_dist_err))
    ld.add_action(DeclareLaunchArgument("neural_obstacle_clearance", default_value=neural_obstacle_clearance))
    ld.add_action(DeclareLaunchArgument("direct_neural_runtime_backend", default_value=direct_neural_runtime_backend))
    ld.add_action(DeclareLaunchArgument("direct_neural_checkpoint_path", default_value=direct_neural_checkpoint_path))
    ld.add_action(DeclareLaunchArgument("direct_neural_query_dt", default_value=direct_neural_query_dt))
    ld.add_action(DeclareLaunchArgument("direct_neural_max_samples", default_value=direct_neural_max_samples))
    ld.add_action(DeclareLaunchArgument("direct_neural_time_sample_scale", default_value=direct_neural_time_sample_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_weight_scale", default_value=direct_neural_weight_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_reliability_penalty", default_value=direct_neural_reliability_penalty))
    ld.add_action(DeclareLaunchArgument("direct_neural_support_target", default_value=direct_neural_support_target))
    ld.add_action(DeclareLaunchArgument("direct_neural_support_gain", default_value=direct_neural_support_gain))
    ld.add_action(DeclareLaunchArgument("direct_neural_distance_gate", default_value=direct_neural_distance_gate))
    ld.add_action(DeclareLaunchArgument("direct_neural_distance_gate_scale", default_value=direct_neural_distance_gate_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_error_soft_cap", default_value=direct_neural_error_soft_cap))
    ld.add_action(DeclareLaunchArgument("direct_neural_gradient_cap", default_value=direct_neural_gradient_cap))
    ld.add_action(DeclareLaunchArgument("direct_neural_trajectory_smoothing", default_value=direct_neural_trajectory_smoothing))
    ld.add_action(DeclareLaunchArgument("direct_neural_trajectory_weight_soft_cap", default_value=direct_neural_trajectory_weight_soft_cap))
    ld.add_action(DeclareLaunchArgument("direct_neural_tail_weight_scale", default_value=direct_neural_tail_weight_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_gradient_consistency_target", default_value=direct_neural_gradient_consistency_target))
    ld.add_action(DeclareLaunchArgument("direct_neural_gradient_consistency_min_scale", default_value=direct_neural_gradient_consistency_min_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_step_bound", default_value=direct_neural_lbfgs_step_bound))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_mem_size", default_value=direct_neural_lbfgs_mem_size))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_g_epsilon", default_value=direct_neural_lbfgs_g_epsilon))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_f_dec_coeff", default_value=direct_neural_lbfgs_f_dec_coeff))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_curvature_coeff", default_value=direct_neural_lbfgs_curvature_coeff))
    ld.add_action(DeclareLaunchArgument("direct_neural_lbfgs_max_linesearch", default_value=direct_neural_lbfgs_max_linesearch))
    ld.add_action(DeclareLaunchArgument("direct_neural_solver_retry_scale", default_value=direct_neural_solver_retry_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_solver_retry_attempts", default_value=direct_neural_solver_retry_attempts))
    ld.add_action(DeclareLaunchArgument("direct_neural_warmup_initial_scale", default_value=direct_neural_warmup_initial_scale))
    ld.add_action(DeclareLaunchArgument("direct_neural_warmup_iterations", default_value=direct_neural_warmup_iterations))
    ld.add_action(DeclareLaunchArgument("direct_neural_restart_warmup_rounds", default_value=direct_neural_restart_warmup_rounds))
    ld.add_action(DeclareLaunchArgument("neural_support_uncertainty_penalty", default_value=neural_support_uncertainty_penalty))
    ld.add_action(DeclareLaunchArgument("neural_support_uncertainty_gain", default_value=neural_support_uncertainty_gain))
    ld.add_action(DeclareLaunchArgument("enable_data_recording", default_value=enable_data_recording))
    ld.add_action(DeclareLaunchArgument("record_output_root", default_value=record_output_root))
    ld.add_action(DeclareLaunchArgument("record_run_name", default_value=record_run_name))
    ld.add_action(DeclareLaunchArgument("record_max_frames", default_value=record_max_frames))
    ld.add_action(DeclareLaunchArgument("record_require_depth", default_value=record_require_depth))
    ld.add_action(DeclareLaunchArgument("record_require_plan_success", default_value=record_require_plan_success))
    ld.add_action(DeclareLaunchArgument("record_save_every_n_frames", default_value=record_save_every_n_frames))
    ld.add_action(DeclareLaunchArgument("enable_neural_monitor", default_value=enable_neural_monitor))
    ld.add_action(DeclareLaunchArgument("neural_checkpoint_path", default_value=neural_checkpoint_path))
    ld.add_action(DeclareLaunchArgument("neural_config_path", default_value=neural_config_path))
    ld.add_action(DeclareLaunchArgument("neural_safe_margin", default_value=neural_safe_margin))
    ld.add_action(DeclareLaunchArgument("neural_max_cloud_points", default_value=neural_max_cloud_points))
    ld.add_action(DeclareLaunchArgument("neural_path_stride", default_value=neural_path_stride))
    ld.add_action(DeclareLaunchArgument("neural_gradient_scale", default_value=neural_gradient_scale))
    ld.add_action(DeclareLaunchArgument("launch_rviz", default_value=launch_rviz))
    ld.add_action(DeclareLaunchArgument("rviz_config", default_value=rviz_config))
    ld.add_action(
        DeclareLaunchArgument("neural_optimizer_query_wait_sec", default_value=neural_optimizer_query_wait_sec)
    )
    ld.add_action(DeclareLaunchArgument("neural_max_guidance_samples", default_value=neural_max_guidance_samples))
    ld.add_action(DeclareLaunchArgument("neural_guidance_support_radius", default_value=neural_guidance_support_radius))
    ld.add_action(
        DeclareLaunchArgument(
            "neural_guidance_min_index_separation",
            default_value=neural_guidance_min_index_separation,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "neural_guidance_publish_penalty_floor",
            default_value=neural_guidance_publish_penalty_floor,
        )
    )
    ld.add_action(ego_launch)
    ld.add_action(frontend_launch)
    ld.add_action(rviz_launch)
    return ld

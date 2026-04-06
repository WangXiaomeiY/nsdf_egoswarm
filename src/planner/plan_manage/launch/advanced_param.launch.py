import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # LaunchConfigurations
    map_size_x = LaunchConfiguration('map_size_x_', default=42.0)
    map_size_y = LaunchConfiguration('map_size_y_', default=30.0)
    map_size_z = LaunchConfiguration('map_size_z_', default=5.0)
    
    odometry_topic = LaunchConfiguration('odometry_topic', default='odom')
    camera_pose_topic = LaunchConfiguration('camera_pose_topic', default='camera_pose')
    depth_topic = LaunchConfiguration('depth_topic', default='depth_image')
    cloud_topic = LaunchConfiguration('cloud_topic', default='cloud')
    
    cx = LaunchConfiguration('cx', default=321.04638671875)
    cy = LaunchConfiguration('cy', default=243.44969177246094)
    fx = LaunchConfiguration('fx', default=387.229248046875)
    fy = LaunchConfiguration('fy', default=387.229248046875)
    
    max_vel = LaunchConfiguration('max_vel', default=2.0)
    max_acc = LaunchConfiguration('max_acc', default=3.0)
    planning_horizon = LaunchConfiguration('planning_horizon', default=7.5)
    
    point_num = LaunchConfiguration('point_num', default=1)
    point0_x = LaunchConfiguration('point0_x', default=0.0)
    point0_y = LaunchConfiguration('point0_y', default=0.0)
    point0_z = LaunchConfiguration('point0_z', default=0.0)
    point1_x = LaunchConfiguration('point1_x', default=10.0)
    point1_y = LaunchConfiguration('point1_y', default=10.0)
    point1_z = LaunchConfiguration('point1_z', default=0.0)
    point2_x = LaunchConfiguration('point2_x', default=20.0)
    point2_y = LaunchConfiguration('point2_y', default=20.0)
    point2_z = LaunchConfiguration('point2_z', default=1.0)
    point3_x = LaunchConfiguration('point3_x', default=-10.0)
    point3_y = LaunchConfiguration('point3_y', default=-10.0)
    point3_z = LaunchConfiguration('point3_z', default=1.0)
    point4_x = LaunchConfiguration('point4_x', default=30.0)
    point4_y = LaunchConfiguration('point4_y', default=30.0)
    point4_z = LaunchConfiguration('point4_z', default=1.0)

    flight_type = LaunchConfiguration('flight_type', default=2)
    use_distinctive_trajs = LaunchConfiguration('use_distinctive_trajs', default=True)
    use_neural_safety_guard = LaunchConfiguration('use_neural_safety_guard', default=False)
    use_neural_optimizer_guidance = LaunchConfiguration('use_neural_optimizer_guidance', default=False)
    use_direct_neural_obstacle_term = LaunchConfiguration('use_direct_neural_obstacle_term', default=False)
    use_neural_query_shadow = LaunchConfiguration('use_neural_query_shadow', default=False)
    use_neural_direct_query_guidance = LaunchConfiguration('use_neural_direct_query_guidance', default=False)
    use_classic_shadow_as_neural_oracle = LaunchConfiguration('use_classic_shadow_as_neural_oracle', default=False)
    use_indexed_neural_guidance = LaunchConfiguration('use_indexed_neural_guidance', default=True)
    indexed_neural_guidance_weight_scale = LaunchConfiguration('indexed_neural_guidance_weight_scale', default=0.35)
    indexed_guidance_max_alignment_distance = LaunchConfiguration('indexed_guidance_max_alignment_distance', default=0.3)
    indexed_guidance_min_penalty = LaunchConfiguration('indexed_guidance_min_penalty', default=0.03)
    indexed_guidance_max_distance_gap = LaunchConfiguration('indexed_guidance_max_distance_gap', default=0.2)
    neural_safety_cost_threshold = LaunchConfiguration('neural_safety_cost_threshold', default=0.1)
    neural_safety_timeout = LaunchConfiguration('neural_safety_timeout', default=0.5)
    neural_safety_replan_cooldown = LaunchConfiguration('neural_safety_replan_cooldown', default=0.5)
    neural_optimizer_guidance_timeout = LaunchConfiguration('neural_optimizer_guidance_timeout', default=0.5)
    neural_query_shadow_timeout = LaunchConfiguration('neural_query_shadow_timeout', default=0.2)
    neural_direct_query_safe_margin = LaunchConfiguration('neural_direct_query_safe_margin', default=0.28)
    neural_direct_query_weight_scale = LaunchConfiguration('neural_direct_query_weight_scale', default=0.35)
    lambda_neural_guidance = LaunchConfiguration('lambda_neural_guidance', default=0.03)
    neural_direct_query_sample_dt = LaunchConfiguration('neural_direct_query_sample_dt', default=0.05)
    neural_direct_query_max_query_points = LaunchConfiguration('neural_direct_query_max_query_points', default=48)
    neural_direct_query_envelope_radius = LaunchConfiguration('neural_direct_query_envelope_radius', default=0.35)
    neural_guidance_max_sample_distance = LaunchConfiguration('neural_guidance_max_sample_distance', default=0.6)
    neural_guidance_min_penalty = LaunchConfiguration('neural_guidance_min_penalty', default=1.0e-2)
    neural_guidance_penalty_cap = LaunchConfiguration('neural_guidance_penalty_cap', default=0.03)
    neural_guidance_softness = LaunchConfiguration('neural_guidance_softness', default=0.15)
    neural_guidance_query_distance_scale = LaunchConfiguration('neural_guidance_query_distance_scale', default=0.35)
    neural_guidance_max_dist_err = LaunchConfiguration('neural_guidance_max_dist_err', default=0.35)
    neural_obstacle_clearance = LaunchConfiguration('neural_obstacle_clearance', default=0.2)
    direct_neural_runtime_backend = LaunchConfiguration('direct_neural_runtime_backend', default='none')
    direct_neural_checkpoint_path = LaunchConfiguration('direct_neural_checkpoint_path', default='')
    direct_neural_query_dt = LaunchConfiguration('direct_neural_query_dt', default=0.08)
    direct_neural_max_samples = LaunchConfiguration('direct_neural_max_samples', default=48)
    direct_neural_time_sample_scale = LaunchConfiguration('direct_neural_time_sample_scale', default=1.0)
    direct_neural_weight_scale = LaunchConfiguration('direct_neural_weight_scale', default=0.4)
    direct_neural_reliability_penalty = LaunchConfiguration('direct_neural_reliability_penalty', default=0.7)
    direct_neural_support_target = LaunchConfiguration('direct_neural_support_target', default=0.6)
    direct_neural_support_gain = LaunchConfiguration('direct_neural_support_gain', default=8.0)
    direct_neural_distance_gate = LaunchConfiguration('direct_neural_distance_gate', default=0.8)
    direct_neural_distance_gate_scale = LaunchConfiguration('direct_neural_distance_gate_scale', default=0.12)
    direct_neural_error_soft_cap = LaunchConfiguration('direct_neural_error_soft_cap', default=0.3)
    direct_neural_gradient_cap = LaunchConfiguration('direct_neural_gradient_cap', default=0.6)
    direct_neural_trajectory_smoothing = LaunchConfiguration('direct_neural_trajectory_smoothing', default=0.5)
    direct_neural_trajectory_weight_soft_cap = LaunchConfiguration('direct_neural_trajectory_weight_soft_cap', default=0.0)
    direct_neural_tail_weight_scale = LaunchConfiguration('direct_neural_tail_weight_scale', default=1.0)
    direct_neural_gradient_consistency_target = LaunchConfiguration('direct_neural_gradient_consistency_target', default=0.0)
    direct_neural_gradient_consistency_min_scale = LaunchConfiguration('direct_neural_gradient_consistency_min_scale', default=1.0)
    direct_neural_lbfgs_step_bound = LaunchConfiguration('direct_neural_lbfgs_step_bound', default=0.0)
    direct_neural_lbfgs_mem_size = LaunchConfiguration('direct_neural_lbfgs_mem_size', default=16)
    direct_neural_lbfgs_g_epsilon = LaunchConfiguration('direct_neural_lbfgs_g_epsilon', default=0.01)
    direct_neural_lbfgs_f_dec_coeff = LaunchConfiguration('direct_neural_lbfgs_f_dec_coeff', default=1.0e-4)
    direct_neural_lbfgs_curvature_coeff = LaunchConfiguration('direct_neural_lbfgs_curvature_coeff', default=0.7)
    direct_neural_lbfgs_max_linesearch = LaunchConfiguration('direct_neural_lbfgs_max_linesearch', default=80)
    direct_neural_solver_retry_scale = LaunchConfiguration('direct_neural_solver_retry_scale', default=0.5)
    direct_neural_solver_retry_attempts = LaunchConfiguration('direct_neural_solver_retry_attempts', default=0)
    direct_neural_warmup_initial_scale = LaunchConfiguration('direct_neural_warmup_initial_scale', default=0.7)
    direct_neural_warmup_iterations = LaunchConfiguration('direct_neural_warmup_iterations', default=4)
    direct_neural_restart_warmup_rounds = LaunchConfiguration('direct_neural_restart_warmup_rounds', default=1)
    neural_support_uncertainty_penalty = LaunchConfiguration('neural_support_uncertainty_penalty', default=0.10)
    neural_support_uncertainty_gain = LaunchConfiguration('neural_support_uncertainty_gain', default=6.0)
    
    obj_num_set = LaunchConfiguration('obj_num_set', default=10)
    
    drone_id = LaunchConfiguration('drone_id', default=0)

    # DeclareLaunchArguments
    map_size_x_arg = DeclareLaunchArgument('map_size_x_', default_value=map_size_x, description='Map size along X')
    map_size_y_arg = DeclareLaunchArgument('map_size_y_', default_value=map_size_y, description='Map size along Y')
    map_size_z_arg = DeclareLaunchArgument('map_size_z_', default_value=map_size_z, description='Map size along Z')
    odometry_topic_arg = DeclareLaunchArgument('odometry_topic', default_value=odometry_topic, description='Odometry topic')
    camera_pose_topic_arg = DeclareLaunchArgument('camera_pose_topic', default_value=camera_pose_topic, description='Camera pose topic')
    depth_topic_arg = DeclareLaunchArgument('depth_topic', default_value=depth_topic, description='Depth topic')
    cloud_topic_arg = DeclareLaunchArgument('cloud_topic', default_value=cloud_topic, description='Point cloud topic')
    cx_arg = DeclareLaunchArgument('cx', default_value=cx, description='Camera intrinsic cx')
    cy_arg = DeclareLaunchArgument('cy', default_value=cy, description='Camera intrinsic cy')
    fx_arg = DeclareLaunchArgument('fx', default_value=fx, description='Camera intrinsic fx')
    fy_arg = DeclareLaunchArgument('fy', default_value=fy, description='Camera intrinsic fy')
    max_vel_arg = DeclareLaunchArgument('max_vel', default_value=max_vel, description='Maximum velocity')
    max_acc_arg = DeclareLaunchArgument('max_acc', default_value=max_acc, description='Maximum acceleration')
    planning_horizon_arg = DeclareLaunchArgument('planning_horizon', default_value=planning_horizon, description='Planning horizon')
    
    point_num_arg = DeclareLaunchArgument('point_num', default_value=point_num, description='Number of waypoints')
    point0_x_arg = DeclareLaunchArgument('point0_x', default_value=point0_x, description='Waypoint 0 X coordinate')
    point0_y_arg = DeclareLaunchArgument('point0_y', default_value=point0_y, description='Waypoint 0 Y coordinate')
    point0_z_arg = DeclareLaunchArgument('point0_z', default_value=point0_z, description='Waypoint 0 Z coordinate')
    point1_x_arg = DeclareLaunchArgument('point1_x', default_value=point1_x, description='Waypoint 1 X coordinate')
    point1_y_arg = DeclareLaunchArgument('point1_y', default_value=point1_y, description='Waypoint 1 Y coordinate')
    point1_z_arg = DeclareLaunchArgument('point1_z', default_value=point1_z, description='Waypoint 1 Z coordinate')
    point2_x_arg = DeclareLaunchArgument('point2_x', default_value=point2_x, description='Waypoint 2 X coordinate')
    point2_y_arg = DeclareLaunchArgument('point2_y', default_value=point2_y, description='Waypoint 2 Y coordinate')
    point2_z_arg = DeclareLaunchArgument('point2_z', default_value=point2_z, description='Waypoint 2 Z coordinate')
    point3_x_arg = DeclareLaunchArgument('point3_x', default_value=point3_x, description='Waypoint 3 X coordinate')
    point3_y_arg = DeclareLaunchArgument('point3_y', default_value=point3_y, description='Waypoint 3 Y coordinate')
    point3_z_arg = DeclareLaunchArgument('point3_z', default_value=point3_z, description='Waypoint 3 Z coordinate')
    point4_x_arg = DeclareLaunchArgument('point4_x', default_value=point4_x, description='Waypoint 4 X coordinate')
    point4_y_arg = DeclareLaunchArgument('point4_y', default_value=point4_y, description='Waypoint 4 Y coordinate')
    point4_z_arg = DeclareLaunchArgument('point4_z', default_value=point4_z, description='Waypoint 4 Z coordinate')
    
    flight_type_arg = DeclareLaunchArgument('flight_type', default_value=flight_type, description='flight_type')
    use_distinctive_trajs_arg = DeclareLaunchArgument('use_distinctive_trajs', default_value=use_distinctive_trajs, description='Use distinctive trajectories')
    use_neural_safety_guard_arg = DeclareLaunchArgument('use_neural_safety_guard', default_value=use_neural_safety_guard, description='Enable neural safety guard')
    use_neural_optimizer_guidance_arg = DeclareLaunchArgument('use_neural_optimizer_guidance', default_value=use_neural_optimizer_guidance, description='Enable neural optimizer guidance')
    use_direct_neural_obstacle_term_arg = DeclareLaunchArgument('use_direct_neural_obstacle_term', default_value=use_direct_neural_obstacle_term, description='Enable direct in-process neural obstacle term inside BsplineOptimizer')
    use_neural_query_shadow_arg = DeclareLaunchArgument('use_neural_query_shadow', default_value=use_neural_query_shadow, description='Enable planner-side neural field shadow queries')
    use_neural_direct_query_guidance_arg = DeclareLaunchArgument('use_neural_direct_query_guidance', default_value=use_neural_direct_query_guidance, description='Use planner-side direct neural queries as optimizer guidance source')
    use_classic_shadow_as_neural_oracle_arg = DeclareLaunchArgument('use_classic_shadow_as_neural_oracle', default_value=use_classic_shadow_as_neural_oracle, description='Bypass neural monitor and use GridMap classic shadow geometry as the neural-primary oracle')
    use_indexed_neural_guidance_arg = DeclareLaunchArgument('use_indexed_neural_guidance', default_value=use_indexed_neural_guidance, description='Enable direct control-point indexed neural guidance')
    indexed_neural_guidance_weight_scale_arg = DeclareLaunchArgument('indexed_neural_guidance_weight_scale', default_value=indexed_neural_guidance_weight_scale, description='Relative weight multiplier for indexed neural guidance')
    indexed_guidance_max_alignment_distance_arg = DeclareLaunchArgument('indexed_guidance_max_alignment_distance', default_value=indexed_guidance_max_alignment_distance, description='Maximum control-point to aligned neural sample distance for indexed guidance')
    indexed_guidance_min_penalty_arg = DeclareLaunchArgument('indexed_guidance_min_penalty', default_value=indexed_guidance_min_penalty, description='Minimum per-sample penalty required to use indexed neural guidance')
    indexed_guidance_max_distance_gap_arg = DeclareLaunchArgument('indexed_guidance_max_distance_gap', default_value=indexed_guidance_max_distance_gap, description='Maximum allowed distance advantage of indexed sample over spatial sample')
    neural_safety_cost_threshold_arg = DeclareLaunchArgument('neural_safety_cost_threshold', default_value=neural_safety_cost_threshold, description='Neural safety guard cost threshold')
    neural_safety_timeout_arg = DeclareLaunchArgument('neural_safety_timeout', default_value=neural_safety_timeout, description='Neural safety guard topic freshness timeout')
    neural_safety_replan_cooldown_arg = DeclareLaunchArgument('neural_safety_replan_cooldown', default_value=neural_safety_replan_cooldown, description='Minimum interval between neural-triggered replans')
    neural_optimizer_guidance_timeout_arg = DeclareLaunchArgument('neural_optimizer_guidance_timeout', default_value=neural_optimizer_guidance_timeout, description='Neural guidance sample freshness timeout')
    neural_query_shadow_timeout_arg = DeclareLaunchArgument('neural_query_shadow_timeout', default_value=neural_query_shadow_timeout, description='Timeout for planner-side neural shadow query service calls')
    neural_direct_query_safe_margin_arg = DeclareLaunchArgument('neural_direct_query_safe_margin', default_value=neural_direct_query_safe_margin, description='Safe margin used to convert planner-side direct neural queries into guidance penalties')
    neural_direct_query_weight_scale_arg = DeclareLaunchArgument('neural_direct_query_weight_scale', default_value=neural_direct_query_weight_scale, description='Extra weight scale applied only to planner-side direct neural query guidance')
    lambda_neural_guidance_arg = DeclareLaunchArgument('lambda_neural_guidance', default_value=lambda_neural_guidance, description='Relative weight of neural guidance obstacle cost')
    neural_direct_query_sample_dt_arg = DeclareLaunchArgument('neural_direct_query_sample_dt', default_value=neural_direct_query_sample_dt, description='Sampling interval for planner-side direct neural trajectory queries')
    neural_direct_query_max_query_points_arg = DeclareLaunchArgument('neural_direct_query_max_query_points', default_value=neural_direct_query_max_query_points, description='Maximum number of spline samples per direct neural query request')
    neural_direct_query_envelope_radius_arg = DeclareLaunchArgument('neural_direct_query_envelope_radius', default_value=neural_direct_query_envelope_radius, description='Cross-section radius used for planner-side direct neural query envelope sampling')
    neural_guidance_max_sample_distance_arg = DeclareLaunchArgument('neural_guidance_max_sample_distance', default_value=neural_guidance_max_sample_distance, description='Maximum control-point to sample distance for neural guidance')
    neural_guidance_min_penalty_arg = DeclareLaunchArgument('neural_guidance_min_penalty', default_value=neural_guidance_min_penalty, description='Minimum per-sample penalty required to activate neural guidance')
    neural_guidance_penalty_cap_arg = DeclareLaunchArgument('neural_guidance_penalty_cap', default_value=neural_guidance_penalty_cap, description='Penalty normalization cap for soft neural guidance shaping')
    neural_guidance_softness_arg = DeclareLaunchArgument('neural_guidance_softness', default_value=neural_guidance_softness, description='Softness term used to smooth neural guidance distance penalties')
    neural_guidance_query_distance_scale_arg = DeclareLaunchArgument('neural_guidance_query_distance_scale', default_value=neural_guidance_query_distance_scale, description='Decay scale for control-point to query-point distance when weighting neural guidance')
    neural_guidance_max_dist_err_arg = DeclareLaunchArgument('neural_guidance_max_dist_err', default_value=neural_guidance_max_dist_err, description='Maximum capped clearance error used by soft neural guidance shaping')
    neural_obstacle_clearance_arg = DeclareLaunchArgument('neural_obstacle_clearance', default_value=neural_obstacle_clearance, description='Safe clearance used by neural-primary obstacle cost and seed shaping')
    direct_neural_runtime_backend_arg = DeclareLaunchArgument('direct_neural_runtime_backend', default_value=direct_neural_runtime_backend, description='Direct neural runtime backend used by BsplineOptimizer')
    direct_neural_checkpoint_path_arg = DeclareLaunchArgument('direct_neural_checkpoint_path', default_value=direct_neural_checkpoint_path, description='Artifact path used by the direct neural runtime')
    direct_neural_query_dt_arg = DeclareLaunchArgument('direct_neural_query_dt', default_value=direct_neural_query_dt, description='Sampling interval for direct neural obstacle term trajectory queries')
    direct_neural_max_samples_arg = DeclareLaunchArgument('direct_neural_max_samples', default_value=direct_neural_max_samples, description='Maximum number of direct neural obstacle samples evaluated per optimization step')
    direct_neural_time_sample_scale_arg = DeclareLaunchArgument('direct_neural_time_sample_scale', default_value=direct_neural_time_sample_scale, description='Multiplier applied to the direct neural obstacle term trajectory time-sample density before enforcing max_samples')
    direct_neural_weight_scale_arg = DeclareLaunchArgument('direct_neural_weight_scale', default_value=direct_neural_weight_scale, description='Relative weight of the direct neural obstacle term inside the Bspline optimizer')
    direct_neural_reliability_penalty_arg = DeclareLaunchArgument('direct_neural_reliability_penalty', default_value=direct_neural_reliability_penalty, description='Reliability discount applied by the direct neural obstacle term when support is low')
    direct_neural_support_target_arg = DeclareLaunchArgument('direct_neural_support_target', default_value=direct_neural_support_target, description='Support target below which the direct neural obstacle term starts discounting clearance')
    direct_neural_support_gain_arg = DeclareLaunchArgument('direct_neural_support_gain', default_value=direct_neural_support_gain, description='Gain of the bounded exponential support discount used by the direct neural obstacle term')
    direct_neural_distance_gate_arg = DeclareLaunchArgument('direct_neural_distance_gate', default_value=direct_neural_distance_gate, description='Distance threshold below which low support starts reducing effective clearance')
    direct_neural_distance_gate_scale_arg = DeclareLaunchArgument('direct_neural_distance_gate_scale', default_value=direct_neural_distance_gate_scale, description='Scale of the bounded exponential distance gate used by the direct neural obstacle term')
    direct_neural_error_soft_cap_arg = DeclareLaunchArgument('direct_neural_error_soft_cap', default_value=direct_neural_error_soft_cap, description='Soft cap applied to per-sample direct neural clearance error before penalty shaping')
    direct_neural_gradient_cap_arg = DeclareLaunchArgument('direct_neural_gradient_cap', default_value=direct_neural_gradient_cap, description='Per-sample gradient norm cap applied to the direct neural obstacle term')
    direct_neural_trajectory_smoothing_arg = DeclareLaunchArgument('direct_neural_trajectory_smoothing', default_value=direct_neural_trajectory_smoothing, description='Blend factor for trajectory-wise smoothing of direct neural sample weights')
    direct_neural_trajectory_weight_soft_cap_arg = DeclareLaunchArgument('direct_neural_trajectory_weight_soft_cap', default_value=direct_neural_trajectory_weight_soft_cap, description='Soft cap applied to the aggregate trajectory weight of the direct neural obstacle term')
    direct_neural_tail_weight_scale_arg = DeclareLaunchArgument('direct_neural_tail_weight_scale', default_value=direct_neural_tail_weight_scale, description='Smooth end-of-trajectory weight scale applied to direct neural sample weights')
    direct_neural_gradient_consistency_target_arg = DeclareLaunchArgument('direct_neural_gradient_consistency_target', default_value=direct_neural_gradient_consistency_target, description='Target local cosine similarity above which direct neural gradients keep full weight')
    direct_neural_gradient_consistency_min_scale_arg = DeclareLaunchArgument('direct_neural_gradient_consistency_min_scale', default_value=direct_neural_gradient_consistency_min_scale, description='Minimum sample weight kept when local direct neural gradient consistency is poor')
    direct_neural_lbfgs_step_bound_arg = DeclareLaunchArgument('direct_neural_lbfgs_step_bound', default_value=direct_neural_lbfgs_step_bound, description='Maximum control-point displacement per L-BFGS line-search step when the direct neural obstacle term is enabled')
    direct_neural_lbfgs_mem_size_arg = DeclareLaunchArgument('direct_neural_lbfgs_mem_size', default_value=direct_neural_lbfgs_mem_size, description='L-BFGS history size used by the direct-term rebound solver')
    direct_neural_lbfgs_g_epsilon_arg = DeclareLaunchArgument('direct_neural_lbfgs_g_epsilon', default_value=direct_neural_lbfgs_g_epsilon, description='Gradient-norm termination threshold used by the direct-term rebound L-BFGS solver')
    direct_neural_lbfgs_f_dec_coeff_arg = DeclareLaunchArgument('direct_neural_lbfgs_f_dec_coeff', default_value=direct_neural_lbfgs_f_dec_coeff, description='Wolfe sufficient decrease coefficient used by the direct-term rebound L-BFGS line search')
    direct_neural_lbfgs_curvature_coeff_arg = DeclareLaunchArgument('direct_neural_lbfgs_curvature_coeff', default_value=direct_neural_lbfgs_curvature_coeff, description='Wolfe curvature coefficient used by the direct-term rebound L-BFGS line search')
    direct_neural_lbfgs_max_linesearch_arg = DeclareLaunchArgument('direct_neural_lbfgs_max_linesearch', default_value=direct_neural_lbfgs_max_linesearch, description='Maximum number of line-search evaluations used by the direct-term rebound L-BFGS solver')
    direct_neural_solver_retry_scale_arg = DeclareLaunchArgument('direct_neural_solver_retry_scale', default_value=direct_neural_solver_retry_scale, description='Additional direct-term activation multiplier applied after retryable solver errors')
    direct_neural_solver_retry_attempts_arg = DeclareLaunchArgument('direct_neural_solver_retry_attempts', default_value=direct_neural_solver_retry_attempts, description='Number of same-seed retry attempts after retryable direct-term solver errors')
    direct_neural_warmup_initial_scale_arg = DeclareLaunchArgument('direct_neural_warmup_initial_scale', default_value=direct_neural_warmup_initial_scale, description='Initial activation scale applied to the direct neural obstacle term before warmup ramp-in')
    direct_neural_warmup_iterations_arg = DeclareLaunchArgument('direct_neural_warmup_iterations', default_value=direct_neural_warmup_iterations, description='Number of L-BFGS iterations used to ramp the direct neural obstacle term toward full strength')
    direct_neural_restart_warmup_rounds_arg = DeclareLaunchArgument('direct_neural_restart_warmup_rounds', default_value=direct_neural_restart_warmup_rounds, description='Number of rebound restart rounds over which the direct neural warmup start scale ramps toward full strength')
    neural_support_uncertainty_penalty_arg = DeclareLaunchArgument('neural_support_uncertainty_penalty', default_value=neural_support_uncertainty_penalty, description='Bounded uncertainty discount applied by neural-primary safety near low-support regions')
    neural_support_uncertainty_gain_arg = DeclareLaunchArgument('neural_support_uncertainty_gain', default_value=neural_support_uncertainty_gain, description='Gain of the bounded uncertainty discount used by neural-primary safety')
    obj_num_set_arg = DeclareLaunchArgument('obj_num_set', default_value=obj_num_set, description='Number of objects')
    drone_id_arg = DeclareLaunchArgument('drone_id', default_value=drone_id, description='Drone ID')

    # Ego Planner Node
    ego_planner_node = Node(
        package='ego_planner',
        executable='ego_planner_node',
        name=['drone_', drone_id, '_ego_planner_node'],
        output='screen',
        remappings=[
            ('odom_world', ['drone_', drone_id, '_', odometry_topic]),
            ('planning/bspline', ['drone_', drone_id, '_planning/bspline']),
            ('planning/data_display', ['drone_', drone_id, '_planning/data_display']),
            ('planning/broadcast_bspline_from_planner', '/broadcast_bspline'),
            ('planning/broadcast_bspline_to_planner', '/broadcast_bspline'),
            
            ('goal_point', ['drone_', drone_id, '_plan_vis/goal_point']),
            ('global_list', ['drone_', drone_id, '_plan_vis/global_list']),
            ('init_list', ['drone_', drone_id, '_plan_vis/init_list']),
            ('optimal_list', ['drone_', drone_id, '_plan_vis/optimal_list']),
            ('a_star_list', ['drone_', drone_id, '_plan_vis/a_star_list']),
            
            ('grid_map/odom', ['drone_', drone_id, '_', odometry_topic]),
            ('grid_map/cloud', ['drone_', drone_id, '_', cloud_topic]),
            ('grid_map/pose', ['drone_', drone_id, '_', camera_pose_topic]),
            ('grid_map/depth', ['drone_', drone_id, '_', depth_topic]),
            ('grid_map/occupancy_inflate', ['drone_', drone_id, '_grid/grid_map/occupancy_inflate']),
            ('learning/neural_obstacle_cost', ['drone_', drone_id, '_learning/neural_obstacle_cost']),
            ('learning/neural_field_samples', ['drone_', drone_id, '_learning/neural_field_samples']),
            ('learning/classic_field_samples', ['drone_', drone_id, '_learning/classic_field_samples']),
            ('learning/query_distance_field', ['drone_', drone_id, '_learning/query_distance_field'])
        ],
        parameters=[
            {'fsm/flight_type': flight_type},
            {'fsm/thresh_replan_time': 1.0},
            {'fsm/thresh_no_replan_meter': 1.0},
            {'fsm/planning_horizon': planning_horizon},
            {'fsm/planning_horizen_time': 3.0},
            {'fsm/emergency_time': 1.0},
            {'fsm/realworld_experiment': False},
            {'fsm/fail_safe': True},
            {'fsm/use_neural_safety_guard': use_neural_safety_guard},
            {'fsm/use_neural_optimizer_guidance': use_neural_optimizer_guidance},
            {'fsm/use_neural_primary': use_neural_optimizer_guidance},
            {'fsm/use_neural_query_shadow': use_neural_query_shadow},
            {'fsm/use_neural_direct_query_guidance': use_neural_direct_query_guidance},
            {'fsm/use_classic_shadow_as_neural_oracle': use_classic_shadow_as_neural_oracle},
            {'fsm/neural_safety_cost_threshold': neural_safety_cost_threshold},
            {'fsm/neural_safety_timeout': neural_safety_timeout},
            {'fsm/neural_safety_replan_cooldown': neural_safety_replan_cooldown},
            {'fsm/neural_optimizer_guidance_timeout': neural_optimizer_guidance_timeout},
            {'fsm/neural_primary_timeout': neural_optimizer_guidance_timeout},
            {'fsm/neural_query_shadow_timeout': neural_query_shadow_timeout},
            {'fsm/neural_direct_query_safe_margin': neural_direct_query_safe_margin},
            {'fsm/neural_direct_query_weight_scale': neural_direct_query_weight_scale},
            {'fsm/neural_direct_query_sample_dt': neural_direct_query_sample_dt},
            {'fsm/neural_direct_query_max_query_points': neural_direct_query_max_query_points},
            {'fsm/neural_direct_query_envelope_radius': neural_direct_query_envelope_radius},
            {'fsm/neural_min_support': 0.5},
            {'fsm/neural_max_low_support_ratio': 0.35},
            {'fsm/neural_hover_clearance': 0.2},
            {'fsm/neural_support_gate_clearance': 0.45},
            {'fsm/neural_support_uncertainty_penalty': neural_support_uncertainty_penalty},
            {'fsm/neural_support_uncertainty_gain': neural_support_uncertainty_gain},
            
            {'fsm/waypoint_num': point_num},
            {'fsm/waypoint0_x': point0_x},
            {'fsm/waypoint0_y': point0_y},
            {'fsm/waypoint0_z': point0_z},
            {'fsm/waypoint1_x': point1_x},
            {'fsm/waypoint1_y': point1_y},
            {'fsm/waypoint1_z': point1_z},
            {'fsm/waypoint2_x': point2_x},
            {'fsm/waypoint2_y': point2_y},
            {'fsm/waypoint2_z': point2_z},
            {'fsm/waypoint3_x': point3_x},
            {'fsm/waypoint3_y': point3_y},
            {'fsm/waypoint3_z': point3_z},
            {'fsm/waypoint4_x': point4_x},
            {'fsm/waypoint4_y': point4_y},
            {'fsm/waypoint4_z': point4_z},
            
            {'grid_map/resolution': 0.1},
            {'grid_map/map_size_x': map_size_x},
            {'grid_map/map_size_y': map_size_y},
            {'grid_map/map_size_z': map_size_z},
            {'grid_map/local_update_range_x': 5.5},
            {'grid_map/local_update_range_y': 5.5},
            {'grid_map/local_update_range_z': 4.5},
            {'grid_map/obstacles_inflation': 0.099},
            {'grid_map/local_map_margin': 10},
            {'grid_map/ground_height': -0.01},
            # camera parameter
            {'grid_map/cx': cx},
            {'grid_map/cy': cy},
            {'grid_map/fx': fx},
            {'grid_map/fy': fy},
            # depth filter
            {'grid_map/use_depth_filter': True},
            {'grid_map/depth_filter_tolerance': 0.15},
            {'grid_map/depth_filter_maxdist': 5.0},
            {'grid_map/depth_filter_mindist': 0.2},
            {'grid_map/depth_filter_margin': 2},
            {'grid_map/k_depth_scaling_factor': 1000.0},
            {'grid_map/skip_pixel': 2},
            # local fusion
            {'grid_map/p_hit': 0.65},
            {'grid_map/p_miss': 0.35},
            {'grid_map/p_min': 0.12},
            {'grid_map/p_max': 0.90},
            {'grid_map/p_occ': 0.80},
            {'grid_map/min_ray_length': 0.1},
            {'grid_map/max_ray_length': 4.5},
            
            {'grid_map/virtual_ceil_height': 2.9},
            {'grid_map/visualization_truncate_height': 1.8},
            {'grid_map/show_occ_time': False},
            {'grid_map/pose_type': 1},
            {'grid_map/frame_id': "world"},
            # planner manager
            {'manager/max_vel': max_vel},
            {'manager/max_acc': max_acc},
            {'manager/max_jerk': 4.0},
            {'manager/control_points_distance': 0.4},
            {'manager/feasibility_tolerance': 0.05},
            {'manager/planning_horizon': planning_horizon},
            {'manager/use_distinctive_trajs': use_distinctive_trajs},
            {'manager/drone_id': drone_id},
            # Trajectory optimization parameters
            {'optimization/lambda_smooth': 1.0},
            {'optimization/lambda_collision': 0.5},
            {'optimization/lambda_feasibility': 0.1},
            {'optimization/lambda_fitness': 1.0},
            {'optimization/use_neural_guidance': use_neural_optimizer_guidance},
            {'optimization/use_neural_obstacle_oracle': use_neural_optimizer_guidance},
            {'optimization/use_direct_neural_obstacle_term': use_direct_neural_obstacle_term},
            {'optimization/use_indexed_neural_guidance': use_indexed_neural_guidance},
            {'optimization/lambda_neural_guidance': lambda_neural_guidance},
            {'optimization/indexed_neural_guidance_weight_scale': indexed_neural_guidance_weight_scale},
            {'optimization/indexed_guidance_max_alignment_distance': indexed_guidance_max_alignment_distance},
            {'optimization/indexed_guidance_min_penalty': indexed_guidance_min_penalty},
            {'optimization/indexed_guidance_max_distance_gap': indexed_guidance_max_distance_gap},
            {'optimization/neural_guidance_max_sample_distance': neural_guidance_max_sample_distance},
            {'optimization/neural_guidance_min_penalty': neural_guidance_min_penalty},
            {'optimization/neural_guidance_penalty_cap': neural_guidance_penalty_cap},
            {'optimization/neural_guidance_softness': neural_guidance_softness},
            {'optimization/neural_guidance_query_distance_scale': neural_guidance_query_distance_scale},
            {'optimization/neural_guidance_max_dist_err': neural_guidance_max_dist_err},
            {'optimization/neural_obstacle_min_support': 0.5},
            {'optimization/neural_obstacle_clearance': neural_obstacle_clearance},
            {'optimization/direct_neural_runtime_backend': direct_neural_runtime_backend},
            {'optimization/direct_neural_checkpoint_path': direct_neural_checkpoint_path},
            {'optimization/direct_neural_query_dt': direct_neural_query_dt},
            {'optimization/direct_neural_max_samples': direct_neural_max_samples},
            {'optimization/direct_neural_time_sample_scale': direct_neural_time_sample_scale},
            {'optimization/direct_neural_weight_scale': direct_neural_weight_scale},
            {'optimization/direct_neural_reliability_penalty': direct_neural_reliability_penalty},
            {'optimization/direct_neural_support_target': direct_neural_support_target},
            {'optimization/direct_neural_support_gain': direct_neural_support_gain},
            {'optimization/direct_neural_distance_gate': direct_neural_distance_gate},
            {'optimization/direct_neural_distance_gate_scale': direct_neural_distance_gate_scale},
            {'optimization/direct_neural_error_soft_cap': direct_neural_error_soft_cap},
            {'optimization/direct_neural_gradient_cap': direct_neural_gradient_cap},
            {'optimization/direct_neural_trajectory_smoothing': direct_neural_trajectory_smoothing},
            {'optimization/direct_neural_trajectory_weight_soft_cap': direct_neural_trajectory_weight_soft_cap},
            {'optimization/direct_neural_tail_weight_scale': direct_neural_tail_weight_scale},
            {'optimization/direct_neural_gradient_consistency_target': direct_neural_gradient_consistency_target},
            {'optimization/direct_neural_gradient_consistency_min_scale': direct_neural_gradient_consistency_min_scale},
            {'optimization/direct_neural_lbfgs_step_bound': direct_neural_lbfgs_step_bound},
            {'optimization/direct_neural_lbfgs_mem_size': direct_neural_lbfgs_mem_size},
            {'optimization/direct_neural_lbfgs_g_epsilon': direct_neural_lbfgs_g_epsilon},
            {'optimization/direct_neural_lbfgs_f_dec_coeff': direct_neural_lbfgs_f_dec_coeff},
            {'optimization/direct_neural_lbfgs_curvature_coeff': direct_neural_lbfgs_curvature_coeff},
            {'optimization/direct_neural_lbfgs_max_linesearch': direct_neural_lbfgs_max_linesearch},
            {'optimization/direct_neural_solver_retry_scale': direct_neural_solver_retry_scale},
            {'optimization/direct_neural_solver_retry_attempts': direct_neural_solver_retry_attempts},
            {'optimization/direct_neural_warmup_initial_scale': direct_neural_warmup_initial_scale},
            {'optimization/direct_neural_warmup_iterations': direct_neural_warmup_iterations},
            {'optimization/direct_neural_restart_warmup_rounds': direct_neural_restart_warmup_rounds},
            {'optimization/dist0': 0.5},
            {'optimization/swarm_clearance': 0.5},
            {'optimization/max_vel': max_vel},
            {'optimization/max_acc': max_acc},

            # B-Spline parameters
            {'bspline/limit_vel': max_vel},
            {'bspline/limit_acc': max_acc},
            {'bspline/limit_ratio': 1.1},

            # Object prediction parameters
            {'prediction/obj_num': obj_num_set},
            {'prediction/lambda': 1.0},
            {'prediction/predict_rate': 1.0}
        ]
    )

    # Create LaunchDescription
    ld = LaunchDescription()

    # Add LaunchArguments
    ld.add_action(map_size_x_arg)
    ld.add_action(map_size_y_arg)
    ld.add_action(map_size_z_arg)
    ld.add_action(odometry_topic_arg)
    ld.add_action(camera_pose_topic_arg)
    ld.add_action(depth_topic_arg)
    ld.add_action(cloud_topic_arg)
    ld.add_action(cx_arg)
    ld.add_action(cy_arg)
    ld.add_action(fx_arg)
    ld.add_action(fy_arg)
    ld.add_action(max_vel_arg)
    ld.add_action(max_acc_arg)
    ld.add_action(planning_horizon_arg)
    
    ld.add_action(point_num_arg)
    ld.add_action(point0_x_arg)
    ld.add_action(point0_y_arg)
    ld.add_action(point0_z_arg)
    ld.add_action(point1_x_arg)
    ld.add_action(point1_y_arg)
    ld.add_action(point1_z_arg)
    ld.add_action(point2_x_arg)
    ld.add_action(point2_y_arg)
    ld.add_action(point2_z_arg)
    ld.add_action(point3_x_arg)
    ld.add_action(point3_y_arg)
    ld.add_action(point3_z_arg)
    ld.add_action(point4_x_arg)
    ld.add_action(point4_y_arg)
    ld.add_action(point4_z_arg)
    
    ld.add_action(flight_type_arg)
    ld.add_action(use_distinctive_trajs_arg)
    ld.add_action(use_neural_safety_guard_arg)
    ld.add_action(use_neural_optimizer_guidance_arg)
    ld.add_action(use_direct_neural_obstacle_term_arg)
    ld.add_action(use_neural_query_shadow_arg)
    ld.add_action(use_neural_direct_query_guidance_arg)
    ld.add_action(use_classic_shadow_as_neural_oracle_arg)
    ld.add_action(use_indexed_neural_guidance_arg)
    ld.add_action(indexed_neural_guidance_weight_scale_arg)
    ld.add_action(indexed_guidance_max_alignment_distance_arg)
    ld.add_action(indexed_guidance_min_penalty_arg)
    ld.add_action(indexed_guidance_max_distance_gap_arg)
    ld.add_action(neural_safety_cost_threshold_arg)
    ld.add_action(neural_safety_timeout_arg)
    ld.add_action(neural_safety_replan_cooldown_arg)
    ld.add_action(neural_optimizer_guidance_timeout_arg)
    ld.add_action(neural_query_shadow_timeout_arg)
    ld.add_action(neural_direct_query_safe_margin_arg)
    ld.add_action(neural_direct_query_weight_scale_arg)
    ld.add_action(lambda_neural_guidance_arg)
    ld.add_action(neural_direct_query_sample_dt_arg)
    ld.add_action(neural_direct_query_max_query_points_arg)
    ld.add_action(neural_direct_query_envelope_radius_arg)
    ld.add_action(neural_guidance_max_sample_distance_arg)
    ld.add_action(neural_guidance_min_penalty_arg)
    ld.add_action(neural_guidance_penalty_cap_arg)
    ld.add_action(neural_guidance_softness_arg)
    ld.add_action(neural_guidance_query_distance_scale_arg)
    ld.add_action(neural_guidance_max_dist_err_arg)
    ld.add_action(neural_obstacle_clearance_arg)
    ld.add_action(direct_neural_runtime_backend_arg)
    ld.add_action(direct_neural_checkpoint_path_arg)
    ld.add_action(direct_neural_query_dt_arg)
    ld.add_action(direct_neural_max_samples_arg)
    ld.add_action(direct_neural_time_sample_scale_arg)
    ld.add_action(direct_neural_weight_scale_arg)
    ld.add_action(direct_neural_reliability_penalty_arg)
    ld.add_action(direct_neural_support_target_arg)
    ld.add_action(direct_neural_support_gain_arg)
    ld.add_action(direct_neural_distance_gate_arg)
    ld.add_action(direct_neural_distance_gate_scale_arg)
    ld.add_action(direct_neural_error_soft_cap_arg)
    ld.add_action(direct_neural_gradient_cap_arg)
    ld.add_action(direct_neural_trajectory_smoothing_arg)
    ld.add_action(direct_neural_trajectory_weight_soft_cap_arg)
    ld.add_action(direct_neural_tail_weight_scale_arg)
    ld.add_action(direct_neural_gradient_consistency_target_arg)
    ld.add_action(direct_neural_gradient_consistency_min_scale_arg)
    ld.add_action(direct_neural_lbfgs_step_bound_arg)
    ld.add_action(direct_neural_lbfgs_mem_size_arg)
    ld.add_action(direct_neural_lbfgs_g_epsilon_arg)
    ld.add_action(direct_neural_lbfgs_f_dec_coeff_arg)
    ld.add_action(direct_neural_lbfgs_curvature_coeff_arg)
    ld.add_action(direct_neural_lbfgs_max_linesearch_arg)
    ld.add_action(direct_neural_solver_retry_scale_arg)
    ld.add_action(direct_neural_solver_retry_attempts_arg)
    ld.add_action(direct_neural_warmup_initial_scale_arg)
    ld.add_action(direct_neural_warmup_iterations_arg)
    ld.add_action(direct_neural_restart_warmup_rounds_arg)
    ld.add_action(neural_support_uncertainty_penalty_arg)
    ld.add_action(neural_support_uncertainty_gain_arg)
    ld.add_action(obj_num_set_arg)
    ld.add_action(drone_id_arg)


    # Add Node
    ld.add_action(ego_planner_node)

    return ld

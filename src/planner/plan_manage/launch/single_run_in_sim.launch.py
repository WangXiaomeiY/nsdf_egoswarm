import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import PythonExpression
from launch.conditions import IfCondition, UnlessCondition

def generate_launch_description():
    # 定义参数的 LaunchConfiguration
    obj_num = LaunchConfiguration('obj_num', default=10)
    drone_id = LaunchConfiguration('drone_id', default=0)
    
    map_size_x = LaunchConfiguration('map_size_x', default = 50.0)
    map_size_y = LaunchConfiguration('map_size_y', default = 25.0)
    map_size_z = LaunchConfiguration('map_size_z', default = 2.0)
    odom_topic = LaunchConfiguration('odom_topic', default = 'visual_slam/odom')
    local_sensing_executable = LaunchConfiguration('local_sensing_executable', default='pointcloud_render_node')
    
    
    # 声明全局参数
    obj_num_cmd = DeclareLaunchArgument('obj_num', default_value=obj_num, description='Number of objects')
    drone_id_cmd = DeclareLaunchArgument('drone_id', default_value=drone_id, description='Drone ID')
    
    map_size_x_cmd = DeclareLaunchArgument('map_size_x', default_value=map_size_x, description='Map size along x')
    map_size_y_cmd = DeclareLaunchArgument('map_size_y', default_value=map_size_y, description='Map size along y')
    map_size_z_cmd = DeclareLaunchArgument('map_size_z', default_value=map_size_z, description='Map size along z')
    odom_topic_cmd = DeclareLaunchArgument('odom_topic', default_value=odom_topic, description='Odometry topic')
    local_sensing_executable_cmd = DeclareLaunchArgument(
        'local_sensing_executable',
        default_value=local_sensing_executable,
        description='Executable used for local sensing simulation',
    )

    # 地图属性以及是否使用动力学仿真
    use_mockamap = LaunchConfiguration('use_mockamap', default=False) # map_generator or mockamap 
    map_generator_seed = LaunchConfiguration('map_generator_seed', default=1)
    mockamap_seed = LaunchConfiguration('mockamap_seed', default=127)
    
    use_mockamap_cmd = DeclareLaunchArgument('use_mockamap', default_value=use_mockamap, description='Choose map type, map_generator or mockamap')
    map_generator_seed_cmd = DeclareLaunchArgument('map_generator_seed', default_value=map_generator_seed, description='Random forest map generator seed')
    mockamap_seed_cmd = DeclareLaunchArgument('mockamap_seed', default_value=mockamap_seed, description='Mockamap seed')
    
    use_dynamic = LaunchConfiguration('use_dynamic', default=False)  
    use_dynamic_cmd = DeclareLaunchArgument('use_dynamic', default_value=use_dynamic, description='Use Drone Simulation Considering Dynamics or Not')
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
    use_neural_safety_guard_cmd = DeclareLaunchArgument('use_neural_safety_guard', default_value=use_neural_safety_guard, description='Enable neural safety guard')
    use_neural_optimizer_guidance_cmd = DeclareLaunchArgument('use_neural_optimizer_guidance', default_value=use_neural_optimizer_guidance, description='Enable neural optimizer guidance')
    use_direct_neural_obstacle_term_cmd = DeclareLaunchArgument('use_direct_neural_obstacle_term', default_value=use_direct_neural_obstacle_term, description='Enable direct in-process neural obstacle term')
    use_neural_query_shadow_cmd = DeclareLaunchArgument('use_neural_query_shadow', default_value=use_neural_query_shadow, description='Enable planner-side neural field shadow queries')
    use_neural_direct_query_guidance_cmd = DeclareLaunchArgument('use_neural_direct_query_guidance', default_value=use_neural_direct_query_guidance, description='Use planner-side direct neural queries as optimizer guidance source')
    use_classic_shadow_as_neural_oracle_cmd = DeclareLaunchArgument('use_classic_shadow_as_neural_oracle', default_value=use_classic_shadow_as_neural_oracle, description='Use GridMap classic shadow geometry as neural-primary oracle')
    use_indexed_neural_guidance_cmd = DeclareLaunchArgument('use_indexed_neural_guidance', default_value=use_indexed_neural_guidance, description='Enable direct control-point indexed neural guidance')
    indexed_neural_guidance_weight_scale_cmd = DeclareLaunchArgument('indexed_neural_guidance_weight_scale', default_value=indexed_neural_guidance_weight_scale, description='Relative weight multiplier for indexed neural guidance')
    indexed_guidance_max_alignment_distance_cmd = DeclareLaunchArgument('indexed_guidance_max_alignment_distance', default_value=indexed_guidance_max_alignment_distance, description='Maximum control-point to aligned neural sample distance for indexed guidance')
    indexed_guidance_min_penalty_cmd = DeclareLaunchArgument('indexed_guidance_min_penalty', default_value=indexed_guidance_min_penalty, description='Minimum per-sample penalty required to use indexed neural guidance')
    indexed_guidance_max_distance_gap_cmd = DeclareLaunchArgument('indexed_guidance_max_distance_gap', default_value=indexed_guidance_max_distance_gap, description='Maximum allowed distance advantage of indexed sample over spatial sample')
    neural_safety_cost_threshold_cmd = DeclareLaunchArgument('neural_safety_cost_threshold', default_value=neural_safety_cost_threshold, description='Neural safety guard cost threshold')
    neural_safety_timeout_cmd = DeclareLaunchArgument('neural_safety_timeout', default_value=neural_safety_timeout, description='Neural safety guard freshness timeout')
    neural_safety_replan_cooldown_cmd = DeclareLaunchArgument('neural_safety_replan_cooldown', default_value=neural_safety_replan_cooldown, description='Neural safety guard cooldown')
    neural_optimizer_guidance_timeout_cmd = DeclareLaunchArgument('neural_optimizer_guidance_timeout', default_value=neural_optimizer_guidance_timeout, description='Neural optimizer guidance freshness timeout')
    neural_query_shadow_timeout_cmd = DeclareLaunchArgument('neural_query_shadow_timeout', default_value=neural_query_shadow_timeout, description='Neural shadow query timeout')
    neural_direct_query_safe_margin_cmd = DeclareLaunchArgument('neural_direct_query_safe_margin', default_value=neural_direct_query_safe_margin, description='Safe margin for planner-side direct neural query guidance')
    neural_direct_query_weight_scale_cmd = DeclareLaunchArgument('neural_direct_query_weight_scale', default_value=neural_direct_query_weight_scale, description='Extra weight scale applied only to planner-side direct neural query guidance')
    lambda_neural_guidance_cmd = DeclareLaunchArgument('lambda_neural_guidance', default_value=lambda_neural_guidance, description='Neural optimizer guidance weight')
    neural_direct_query_sample_dt_cmd = DeclareLaunchArgument('neural_direct_query_sample_dt', default_value=neural_direct_query_sample_dt, description='Sampling interval for planner-side direct neural trajectory queries')
    neural_direct_query_max_query_points_cmd = DeclareLaunchArgument('neural_direct_query_max_query_points', default_value=neural_direct_query_max_query_points, description='Maximum number of spline samples per direct neural query request')
    neural_direct_query_envelope_radius_cmd = DeclareLaunchArgument('neural_direct_query_envelope_radius', default_value=neural_direct_query_envelope_radius, description='Cross-section radius used for planner-side direct neural query envelope sampling')
    neural_guidance_max_sample_distance_cmd = DeclareLaunchArgument('neural_guidance_max_sample_distance', default_value=neural_guidance_max_sample_distance, description='Maximum control-point to neural sample distance')
    neural_guidance_min_penalty_cmd = DeclareLaunchArgument('neural_guidance_min_penalty', default_value=neural_guidance_min_penalty, description='Minimum neural sample penalty to activate guidance')
    neural_guidance_penalty_cap_cmd = DeclareLaunchArgument('neural_guidance_penalty_cap', default_value=neural_guidance_penalty_cap, description='Penalty normalization cap for soft neural guidance shaping')
    neural_guidance_softness_cmd = DeclareLaunchArgument('neural_guidance_softness', default_value=neural_guidance_softness, description='Softness term used to smooth neural guidance distance penalties')
    neural_guidance_query_distance_scale_cmd = DeclareLaunchArgument('neural_guidance_query_distance_scale', default_value=neural_guidance_query_distance_scale, description='Decay scale for control-point to query-point distance when weighting neural guidance')
    neural_guidance_max_dist_err_cmd = DeclareLaunchArgument('neural_guidance_max_dist_err', default_value=neural_guidance_max_dist_err, description='Maximum capped clearance error used by soft neural guidance shaping')
    neural_obstacle_clearance_cmd = DeclareLaunchArgument('neural_obstacle_clearance', default_value=neural_obstacle_clearance, description='Safe clearance used by neural-primary obstacle cost and seed shaping')
    direct_neural_runtime_backend_cmd = DeclareLaunchArgument('direct_neural_runtime_backend', default_value=direct_neural_runtime_backend, description='Direct neural runtime backend')
    direct_neural_checkpoint_path_cmd = DeclareLaunchArgument('direct_neural_checkpoint_path', default_value=direct_neural_checkpoint_path, description='Artifact path for the direct neural runtime')
    direct_neural_query_dt_cmd = DeclareLaunchArgument('direct_neural_query_dt', default_value=direct_neural_query_dt, description='Sampling interval for direct neural obstacle term')
    direct_neural_max_samples_cmd = DeclareLaunchArgument('direct_neural_max_samples', default_value=direct_neural_max_samples, description='Maximum direct neural obstacle samples per optimization step')
    direct_neural_time_sample_scale_cmd = DeclareLaunchArgument('direct_neural_time_sample_scale', default_value=direct_neural_time_sample_scale, description='Multiplier applied to direct neural trajectory time-sample density before enforcing max_samples')
    direct_neural_weight_scale_cmd = DeclareLaunchArgument('direct_neural_weight_scale', default_value=direct_neural_weight_scale, description='Relative weight of the direct neural obstacle term')
    direct_neural_reliability_penalty_cmd = DeclareLaunchArgument('direct_neural_reliability_penalty', default_value=direct_neural_reliability_penalty, description='Reliability discount used by the direct neural obstacle term')
    direct_neural_support_target_cmd = DeclareLaunchArgument('direct_neural_support_target', default_value=direct_neural_support_target, description='Support target below which the direct neural obstacle term starts discounting clearance')
    direct_neural_support_gain_cmd = DeclareLaunchArgument('direct_neural_support_gain', default_value=direct_neural_support_gain, description='Gain of the bounded exponential support discount used by the direct neural obstacle term')
    direct_neural_distance_gate_cmd = DeclareLaunchArgument('direct_neural_distance_gate', default_value=direct_neural_distance_gate, description='Distance threshold below which low support starts reducing effective clearance')
    direct_neural_distance_gate_scale_cmd = DeclareLaunchArgument('direct_neural_distance_gate_scale', default_value=direct_neural_distance_gate_scale, description='Scale of the bounded exponential distance gate used by the direct neural obstacle term')
    direct_neural_error_soft_cap_cmd = DeclareLaunchArgument('direct_neural_error_soft_cap', default_value=direct_neural_error_soft_cap, description='Soft cap applied to per-sample direct neural clearance error before penalty shaping')
    direct_neural_gradient_cap_cmd = DeclareLaunchArgument('direct_neural_gradient_cap', default_value=direct_neural_gradient_cap, description='Per-sample gradient norm cap applied to the direct neural obstacle term')
    direct_neural_trajectory_smoothing_cmd = DeclareLaunchArgument('direct_neural_trajectory_smoothing', default_value=direct_neural_trajectory_smoothing, description='Blend factor for trajectory-wise smoothing of direct neural sample weights')
    direct_neural_trajectory_weight_soft_cap_cmd = DeclareLaunchArgument('direct_neural_trajectory_weight_soft_cap', default_value=direct_neural_trajectory_weight_soft_cap, description='Soft cap applied to the aggregate trajectory weight of the direct neural obstacle term')
    direct_neural_tail_weight_scale_cmd = DeclareLaunchArgument('direct_neural_tail_weight_scale', default_value=direct_neural_tail_weight_scale, description='Smooth end-of-trajectory weight scale applied to direct neural sample weights')
    direct_neural_gradient_consistency_target_cmd = DeclareLaunchArgument('direct_neural_gradient_consistency_target', default_value=direct_neural_gradient_consistency_target, description='Target local cosine similarity above which direct neural gradients keep full weight')
    direct_neural_gradient_consistency_min_scale_cmd = DeclareLaunchArgument('direct_neural_gradient_consistency_min_scale', default_value=direct_neural_gradient_consistency_min_scale, description='Minimum sample weight kept when local direct neural gradient consistency is poor')
    direct_neural_lbfgs_step_bound_cmd = DeclareLaunchArgument('direct_neural_lbfgs_step_bound', default_value=direct_neural_lbfgs_step_bound, description='Maximum control-point displacement per L-BFGS line-search step when the direct neural obstacle term is enabled')
    direct_neural_lbfgs_mem_size_cmd = DeclareLaunchArgument('direct_neural_lbfgs_mem_size', default_value=direct_neural_lbfgs_mem_size, description='L-BFGS history size used by the direct-term rebound solver')
    direct_neural_lbfgs_g_epsilon_cmd = DeclareLaunchArgument('direct_neural_lbfgs_g_epsilon', default_value=direct_neural_lbfgs_g_epsilon, description='Gradient-norm termination threshold used by the direct-term rebound L-BFGS solver')
    direct_neural_lbfgs_f_dec_coeff_cmd = DeclareLaunchArgument('direct_neural_lbfgs_f_dec_coeff', default_value=direct_neural_lbfgs_f_dec_coeff, description='Wolfe sufficient decrease coefficient used by the direct-term rebound L-BFGS line search')
    direct_neural_lbfgs_curvature_coeff_cmd = DeclareLaunchArgument('direct_neural_lbfgs_curvature_coeff', default_value=direct_neural_lbfgs_curvature_coeff, description='Wolfe curvature coefficient used by the direct-term rebound L-BFGS line search')
    direct_neural_lbfgs_max_linesearch_cmd = DeclareLaunchArgument('direct_neural_lbfgs_max_linesearch', default_value=direct_neural_lbfgs_max_linesearch, description='Maximum number of line-search evaluations used by the direct-term rebound L-BFGS solver')
    direct_neural_solver_retry_scale_cmd = DeclareLaunchArgument('direct_neural_solver_retry_scale', default_value=direct_neural_solver_retry_scale, description='Additional direct-term activation multiplier applied after retryable solver errors')
    direct_neural_solver_retry_attempts_cmd = DeclareLaunchArgument('direct_neural_solver_retry_attempts', default_value=direct_neural_solver_retry_attempts, description='Number of same-seed retry attempts after retryable direct-term solver errors')
    direct_neural_warmup_initial_scale_cmd = DeclareLaunchArgument('direct_neural_warmup_initial_scale', default_value=direct_neural_warmup_initial_scale, description='Initial activation scale applied to the direct neural obstacle term before warmup ramp-in')
    direct_neural_warmup_iterations_cmd = DeclareLaunchArgument('direct_neural_warmup_iterations', default_value=direct_neural_warmup_iterations, description='Number of L-BFGS iterations used to ramp the direct neural obstacle term toward full strength')
    direct_neural_restart_warmup_rounds_cmd = DeclareLaunchArgument('direct_neural_restart_warmup_rounds', default_value=direct_neural_restart_warmup_rounds, description='Number of rebound restart rounds over which the direct neural warmup start scale ramps toward full strength')
    neural_support_uncertainty_penalty_cmd = DeclareLaunchArgument('neural_support_uncertainty_penalty', default_value=neural_support_uncertainty_penalty, description='Bounded uncertainty discount applied by neural-primary safety near low-support regions')
    neural_support_uncertainty_gain_cmd = DeclareLaunchArgument('neural_support_uncertainty_gain', default_value=neural_support_uncertainty_gain, description='Gain of the bounded uncertainty discount used by neural-primary safety')
    
    # map
    map_generator_node = Node(
        package='map_generator',
        executable='random_forest',
        name='random_forest',
        output='screen',
        parameters=[
            {'map/x_size': 26.0},
            {'map/y_size': 20.0},
            {'map/z_size': 3.0},
            {'map/resolution': 0.1},
            {'ObstacleShape/seed': PythonExpression(['int(', map_generator_seed, ')'])},
            {'map/obs_num': 250},
            {'ObstacleShape/lower_rad': 0.5},
            {'ObstacleShape/upper_rad': 0.7},
            {'ObstacleShape/lower_hei': 0.0},
            {'ObstacleShape/upper_hei': 3.0},
            {'map/circle_num': 250},
            {'ObstacleShape/radius_l': 0.7},
            {'ObstacleShape/radius_h': 0.5},
            {'ObstacleShape/z_l': 0.7},
            {'ObstacleShape/z_h': 0.8},
            {'ObstacleShape/theta': 0.5},
            {'pub_rate': 1.0},
            {'min_distance': 0.8}
        ],
        condition = UnlessCondition(use_mockamap)
    )

    mockamap_node = Node(
        package='mockamap',
        executable='mockamap_node',
        name='mockamap_node',
        output='screen',
        remappings=[
            ('/mock_map', '/map_generator/global_cloud')
        ],
        parameters=[
            {'seed': PythonExpression(['int(', mockamap_seed, ')'])},
            {'update_freq': 0.5},
            {'resolution': 0.1},
            {'x_length': PythonExpression(['int(', map_size_x, ')'])},
            {'y_length': PythonExpression(['int(', map_size_y, ')'])},
            {'z_length': PythonExpression(['int(', map_size_z, ')'])},
            {'type': 1},
            {'complexity': 0.05},
            {'fill': 0.12},
            {'fractal': 1},
            {'attenuation': 0.1}
        ],
        condition = IfCondition(use_mockamap)
    )
    
    # Include advanced parameters
    advanced_param_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ego_planner'), 'launch', 'advanced_param.launch.py')),
        launch_arguments={
            'drone_id': drone_id,
            'map_size_x_': map_size_x,
            'map_size_y_': map_size_y,
            'map_size_z_': map_size_z,
            'odometry_topic': odom_topic,
            'obj_num_set': obj_num,
            
            'camera_pose_topic': 'pcl_render_node/camera_pose',
            'depth_topic': 'pcl_render_node/depth',
            'cloud_topic': 'pcl_render_node/cloud',
            
            'cx': str(321.04638671875),
            'cy': str(243.44969177246094),
            'fx': str(387.229248046875),
            'fy': str(387.229248046875),
            'max_vel': str(2.0),
            'max_acc': str(6.0),
            'planning_horizon': str(7.5),
            'use_distinctive_trajs': 'True',
            'use_neural_safety_guard': use_neural_safety_guard,
            'use_neural_optimizer_guidance': use_neural_optimizer_guidance,
            'use_direct_neural_obstacle_term': use_direct_neural_obstacle_term,
            'use_neural_query_shadow': use_neural_query_shadow,
            'use_neural_direct_query_guidance': use_neural_direct_query_guidance,
            'use_classic_shadow_as_neural_oracle': use_classic_shadow_as_neural_oracle,
            'use_indexed_neural_guidance': use_indexed_neural_guidance,
            'indexed_neural_guidance_weight_scale': indexed_neural_guidance_weight_scale,
            'indexed_guidance_max_alignment_distance': indexed_guidance_max_alignment_distance,
            'indexed_guidance_min_penalty': indexed_guidance_min_penalty,
            'indexed_guidance_max_distance_gap': indexed_guidance_max_distance_gap,
            'neural_safety_cost_threshold': neural_safety_cost_threshold,
            'neural_safety_timeout': neural_safety_timeout,
            'neural_safety_replan_cooldown': neural_safety_replan_cooldown,
            'neural_optimizer_guidance_timeout': neural_optimizer_guidance_timeout,
            'neural_query_shadow_timeout': neural_query_shadow_timeout,
            'neural_direct_query_safe_margin': neural_direct_query_safe_margin,
            'neural_direct_query_weight_scale': neural_direct_query_weight_scale,
            'lambda_neural_guidance': lambda_neural_guidance,
            'neural_direct_query_sample_dt': neural_direct_query_sample_dt,
            'neural_direct_query_max_query_points': neural_direct_query_max_query_points,
            'neural_direct_query_envelope_radius': neural_direct_query_envelope_radius,
            'neural_guidance_max_sample_distance': neural_guidance_max_sample_distance,
            'neural_guidance_min_penalty': neural_guidance_min_penalty,
            'neural_guidance_penalty_cap': neural_guidance_penalty_cap,
            'neural_guidance_softness': neural_guidance_softness,
            'neural_guidance_query_distance_scale': neural_guidance_query_distance_scale,
            'neural_guidance_max_dist_err': neural_guidance_max_dist_err,
            'neural_obstacle_clearance': neural_obstacle_clearance,
            'direct_neural_runtime_backend': direct_neural_runtime_backend,
            'direct_neural_checkpoint_path': direct_neural_checkpoint_path,
            'direct_neural_query_dt': direct_neural_query_dt,
            'direct_neural_max_samples': direct_neural_max_samples,
            'direct_neural_time_sample_scale': direct_neural_time_sample_scale,
            'direct_neural_weight_scale': direct_neural_weight_scale,
            'direct_neural_reliability_penalty': direct_neural_reliability_penalty,
            'direct_neural_support_target': direct_neural_support_target,
            'direct_neural_support_gain': direct_neural_support_gain,
            'direct_neural_distance_gate': direct_neural_distance_gate,
            'direct_neural_distance_gate_scale': direct_neural_distance_gate_scale,
            'direct_neural_error_soft_cap': direct_neural_error_soft_cap,
            'direct_neural_gradient_cap': direct_neural_gradient_cap,
            'direct_neural_trajectory_smoothing': direct_neural_trajectory_smoothing,
            'direct_neural_trajectory_weight_soft_cap': direct_neural_trajectory_weight_soft_cap,
            'direct_neural_tail_weight_scale': direct_neural_tail_weight_scale,
            'direct_neural_gradient_consistency_target': direct_neural_gradient_consistency_target,
            'direct_neural_gradient_consistency_min_scale': direct_neural_gradient_consistency_min_scale,
            'direct_neural_lbfgs_step_bound': direct_neural_lbfgs_step_bound,
            'direct_neural_lbfgs_mem_size': direct_neural_lbfgs_mem_size,
            'direct_neural_lbfgs_g_epsilon': direct_neural_lbfgs_g_epsilon,
            'direct_neural_lbfgs_f_dec_coeff': direct_neural_lbfgs_f_dec_coeff,
            'direct_neural_lbfgs_curvature_coeff': direct_neural_lbfgs_curvature_coeff,
            'direct_neural_lbfgs_max_linesearch': direct_neural_lbfgs_max_linesearch,
            'direct_neural_solver_retry_scale': direct_neural_solver_retry_scale,
            'direct_neural_solver_retry_attempts': direct_neural_solver_retry_attempts,
            'direct_neural_warmup_initial_scale': direct_neural_warmup_initial_scale,
            'direct_neural_warmup_iterations': direct_neural_warmup_iterations,
            'direct_neural_restart_warmup_rounds': direct_neural_restart_warmup_rounds,
            'neural_support_uncertainty_penalty': neural_support_uncertainty_penalty,
            'neural_support_uncertainty_gain': neural_support_uncertainty_gain,
            'flight_type': str(2),
            'point_num': str(4),
            'point0_x': str(15.0),
            'point0_y': str(0.0),
            'point0_z': str(1.0),
            
            'point1_x': str(-15.0),
            'point1_y': str(0.0),
            'point1_z': str(1.0),
            
            'point2_x': str(15.0),
            'point2_y': str(0.0),
            'point2_z': str(1.0),
            
            'point3_x': str(-15.0),
            'point3_y': str(0.0),
            'point3_z': str(1.0),
            
            'point4_x': str(15.0),
            'point4_y': str(0.0),
            'point4_z': str(1.0),
        }.items()
    )
    
    # Trajectory server node
    traj_server_node = Node(
        package='ego_planner',
        executable='traj_server',
        name=['drone_', drone_id, '_traj_server'],
        output='screen',
        remappings=[
            ('position_cmd', ['drone_', drone_id, '_planning/pos_cmd']),
            ('planning/bspline', ['drone_', drone_id, '_planning/bspline'])
        ],
        parameters=[
            {'traj_server/time_forward': 1.0}
        ]
    )
    
    # Include simulator 
    simulator_include = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory('ego_planner'), 'launch', 'simulator.launch.py')),
        launch_arguments={
            'use_dynamic': use_dynamic,
            'drone_id': drone_id,
            'map_size_x_': map_size_x,
            'map_size_y_': map_size_y,
            'map_size_z_': map_size_z,
            'init_x_': str(-15.0),
            'init_y_': str(0.0),
            'init_z_': str(0.1),
            'odometry_topic': odom_topic,
            'local_sensing_executable': local_sensing_executable,
        }.items()
    )
    
    ld = LaunchDescription()
        
    ld.add_action(map_size_x_cmd)
    ld.add_action(map_size_y_cmd)
    ld.add_action(map_size_z_cmd)
    ld.add_action(odom_topic_cmd)
    ld.add_action(local_sensing_executable_cmd)
    ld.add_action(obj_num_cmd)
    ld.add_action(drone_id_cmd)
    ld.add_action(use_dynamic_cmd)
    ld.add_action(use_mockamap_cmd)
    ld.add_action(map_generator_seed_cmd)
    ld.add_action(mockamap_seed_cmd)
    ld.add_action(use_neural_safety_guard_cmd)
    ld.add_action(use_neural_optimizer_guidance_cmd)
    ld.add_action(use_direct_neural_obstacle_term_cmd)
    ld.add_action(use_neural_query_shadow_cmd)
    ld.add_action(use_neural_direct_query_guidance_cmd)
    ld.add_action(use_classic_shadow_as_neural_oracle_cmd)
    ld.add_action(use_indexed_neural_guidance_cmd)
    ld.add_action(indexed_neural_guidance_weight_scale_cmd)
    ld.add_action(indexed_guidance_max_alignment_distance_cmd)
    ld.add_action(indexed_guidance_min_penalty_cmd)
    ld.add_action(indexed_guidance_max_distance_gap_cmd)
    ld.add_action(neural_safety_cost_threshold_cmd)
    ld.add_action(neural_safety_timeout_cmd)
    ld.add_action(neural_safety_replan_cooldown_cmd)
    ld.add_action(neural_optimizer_guidance_timeout_cmd)
    ld.add_action(neural_query_shadow_timeout_cmd)
    ld.add_action(neural_direct_query_safe_margin_cmd)
    ld.add_action(neural_direct_query_weight_scale_cmd)
    ld.add_action(lambda_neural_guidance_cmd)
    ld.add_action(neural_direct_query_sample_dt_cmd)
    ld.add_action(neural_direct_query_max_query_points_cmd)
    ld.add_action(neural_direct_query_envelope_radius_cmd)
    ld.add_action(neural_guidance_max_sample_distance_cmd)
    ld.add_action(neural_guidance_min_penalty_cmd)
    ld.add_action(neural_guidance_penalty_cap_cmd)
    ld.add_action(neural_guidance_softness_cmd)
    ld.add_action(neural_guidance_query_distance_scale_cmd)
    ld.add_action(neural_guidance_max_dist_err_cmd)
    ld.add_action(neural_obstacle_clearance_cmd)
    ld.add_action(direct_neural_runtime_backend_cmd)
    ld.add_action(direct_neural_checkpoint_path_cmd)
    ld.add_action(direct_neural_query_dt_cmd)
    ld.add_action(direct_neural_max_samples_cmd)
    ld.add_action(direct_neural_time_sample_scale_cmd)
    ld.add_action(direct_neural_weight_scale_cmd)
    ld.add_action(direct_neural_reliability_penalty_cmd)
    ld.add_action(direct_neural_support_target_cmd)
    ld.add_action(direct_neural_support_gain_cmd)
    ld.add_action(direct_neural_distance_gate_cmd)
    ld.add_action(direct_neural_distance_gate_scale_cmd)
    ld.add_action(direct_neural_error_soft_cap_cmd)
    ld.add_action(direct_neural_gradient_cap_cmd)
    ld.add_action(direct_neural_trajectory_smoothing_cmd)
    ld.add_action(direct_neural_trajectory_weight_soft_cap_cmd)
    ld.add_action(direct_neural_tail_weight_scale_cmd)
    ld.add_action(direct_neural_gradient_consistency_target_cmd)
    ld.add_action(direct_neural_gradient_consistency_min_scale_cmd)
    ld.add_action(direct_neural_lbfgs_step_bound_cmd)
    ld.add_action(direct_neural_lbfgs_mem_size_cmd)
    ld.add_action(direct_neural_lbfgs_g_epsilon_cmd)
    ld.add_action(direct_neural_lbfgs_f_dec_coeff_cmd)
    ld.add_action(direct_neural_lbfgs_curvature_coeff_cmd)
    ld.add_action(direct_neural_lbfgs_max_linesearch_cmd)
    ld.add_action(direct_neural_solver_retry_scale_cmd)
    ld.add_action(direct_neural_solver_retry_attempts_cmd)
    ld.add_action(direct_neural_warmup_initial_scale_cmd)
    ld.add_action(direct_neural_warmup_iterations_cmd)
    ld.add_action(direct_neural_restart_warmup_rounds_cmd)
    ld.add_action(neural_support_uncertainty_penalty_cmd)
    ld.add_action(neural_support_uncertainty_gain_cmd)

    # 添加 Map Generator 节点
    ld.add_action(map_generator_node)
    ld.add_action(mockamap_node)
    ld.add_action(advanced_param_include)
    ld.add_action(traj_server_node)
    ld.add_action(simulator_include)

    return ld

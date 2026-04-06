import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # LaunchConfiguration definitions
    map_size_x = LaunchConfiguration('map_size_x', default=42.0)
    map_size_y = LaunchConfiguration('map_size_y', default=30.0)
    map_size_z = LaunchConfiguration('map_size_z', default=5.0)
    init_x = LaunchConfiguration('init_x', default=0.0)
    init_y = LaunchConfiguration('init_y', default=0.0)
    init_z = LaunchConfiguration('init_z', default=0.0)
    target_x = LaunchConfiguration('target_x', default=20.0)
    target_y = LaunchConfiguration('target_y', default=20.0)
    target_z = LaunchConfiguration('target_z', default=1.0)
    drone_id = LaunchConfiguration('drone_id', default=0)
    odom_topic = LaunchConfiguration('odom_topic', default='visual_slam/odom')
    local_sensing_executable = LaunchConfiguration('local_sensing_executable', default='pointcloud_render_node')
    obj_num = LaunchConfiguration('obj_num', default=10)
    use_neural_safety_guard = LaunchConfiguration('use_neural_safety_guard', default=False)
    use_neural_optimizer_guidance = LaunchConfiguration('use_neural_optimizer_guidance', default=False)
    use_neural_query_shadow = LaunchConfiguration('use_neural_query_shadow', default=False)
    use_neural_direct_query_guidance = LaunchConfiguration('use_neural_direct_query_guidance', default=False)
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

    # DeclareLaunchArgument definitions
    map_size_x_cmd = DeclareLaunchArgument('map_size_x', default_value=map_size_x, description='Map size along x')
    map_size_y_cmd = DeclareLaunchArgument('map_size_y', default_value=map_size_y, description='Map size along y')
    map_size_z_cmd = DeclareLaunchArgument('map_size_z', default_value=map_size_z, description='Map size along z')
    init_x_cmd = DeclareLaunchArgument('init_x', default_value=init_x, description='Initial x position of the drone')
    init_y_cmd = DeclareLaunchArgument('init_y', default_value=init_y, description='Initial y position of the drone')
    init_z_cmd = DeclareLaunchArgument('init_z', default_value=init_z, description='Initial z position of the drone')
    target_x_cmd = DeclareLaunchArgument('target_x', default_value=target_x, description='Target x position')
    target_y_cmd = DeclareLaunchArgument('target_y', default_value=target_y, description='Target y position')
    target_z_cmd = DeclareLaunchArgument('target_z', default_value=target_z, description='Target z position')
    drone_id_cmd = DeclareLaunchArgument('drone_id', default_value=drone_id, description='ID of the drone')
    odom_topic_cmd = DeclareLaunchArgument('odom_topic', default_value=odom_topic, description='Odometry topic')
    local_sensing_executable_cmd = DeclareLaunchArgument(
        'local_sensing_executable',
        default_value=local_sensing_executable,
        description='Executable used for local sensing simulation',
    )
    obj_num_cmd = DeclareLaunchArgument('obj_num', default_value=obj_num, description='Number of moving objects')
    use_neural_safety_guard_cmd = DeclareLaunchArgument('use_neural_safety_guard', default_value=use_neural_safety_guard, description='Enable neural safety guard')
    use_neural_optimizer_guidance_cmd = DeclareLaunchArgument('use_neural_optimizer_guidance', default_value=use_neural_optimizer_guidance, description='Enable neural optimizer guidance')
    use_neural_query_shadow_cmd = DeclareLaunchArgument('use_neural_query_shadow', default_value=use_neural_query_shadow, description='Enable planner-side neural field shadow queries')
    use_neural_direct_query_guidance_cmd = DeclareLaunchArgument('use_neural_direct_query_guidance', default_value=use_neural_direct_query_guidance, description='Use planner-side direct neural queries as optimizer guidance source')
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

    use_dynamic = LaunchConfiguration('use_dynamic', default=True)  
    use_dynamic_cmd = DeclareLaunchArgument('use_dynamic', default_value=use_dynamic, description='Use Drone Simulation Considering Dynamics or Not')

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
            'max_acc': str(3.0),
            'planning_horizon': str(7.5),
            'use_distinctive_trajs': 'True',
            'use_neural_safety_guard': use_neural_safety_guard,
            'use_neural_optimizer_guidance': use_neural_optimizer_guidance,
            'use_neural_query_shadow': use_neural_query_shadow,
            'use_neural_direct_query_guidance': use_neural_direct_query_guidance,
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
            'flight_type': str(2),
            'point_num': str(1),
            'point0_x': target_x,
            'point0_y': target_y,
            'point0_z': target_z,
            
            'point1_x': str(0.0),
            'point1_y': str(15.0),
            'point1_z': str(1.0),
            
            'point2_x': str(15.0),
            'point2_y': str(0.0),
            'point2_z': str(1.0),
            
            'point3_x': str(0.0),
            'point3_y': str(-15.0),
            'point3_z': str(1.0),
            
            'point4_x': str(-15.0),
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
            'use_dynamic_cmd': use_dynamic,
            'drone_id': drone_id,
            'map_size_x_': map_size_x,
            'map_size_y_': map_size_y,
            'map_size_z_': map_size_z,
            'init_x_': init_x,
            'init_y_': init_y,
            'init_z_': init_z,
            'odometry_topic': odom_topic,
            'local_sensing_executable': local_sensing_executable,
        }.items()
    )

    # Object generator node
    obj_generator_node = Node(
        package='plan_env',
        executable='obj_generator',
        name='obj_generator',
        output='screen',
        parameters=[
            {'obj_generator/obj_num': obj_num},
            {'obj_generator/x_size': 12.0},
            {'obj_generator/y_size': 12.0},
            {'obj_generator/h_size': 1.0},
            {'obj_generator/vel': 1.5},
            {'obj_generator/yaw_dot': 2.0},
            {'obj_generator/acc_r1': 1.0},
            {'obj_generator/acc_r2': 1.0},
            {'obj_generator/acc_z': 0.0},
            {'obj_generator/scale1': 0.5},
            {'obj_generator/scale2': 1.0},
            {'obj_generator/interval': 100.0},
            {'obj_generator/input_type': 1}
        ]
    )

    # Create LaunchDescription and add actions
    ld = LaunchDescription()

    # Add arguments
    ld.add_action(map_size_x_cmd)
    ld.add_action(map_size_y_cmd)
    ld.add_action(map_size_z_cmd)
    ld.add_action(init_x_cmd)
    ld.add_action(init_y_cmd)
    ld.add_action(init_z_cmd)
    ld.add_action(target_x_cmd)
    ld.add_action(target_y_cmd)
    ld.add_action(target_z_cmd)
    ld.add_action(drone_id_cmd)
    ld.add_action(odom_topic_cmd)
    ld.add_action(local_sensing_executable_cmd)
    ld.add_action(obj_num_cmd)
    ld.add_action(use_dynamic_cmd)
    ld.add_action(use_neural_safety_guard_cmd)
    ld.add_action(use_neural_optimizer_guidance_cmd)
    ld.add_action(use_neural_query_shadow_cmd)
    ld.add_action(use_neural_direct_query_guidance_cmd)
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

    # Add nodes and includes
    ld.add_action(advanced_param_include)
    ld.add_action(traj_server_node)
    ld.add_action(simulator_include)
    # ld.add_action(obj_generator_node)    

    return ld

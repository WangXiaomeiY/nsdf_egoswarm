from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_NEURAL_CHECKPOINT = str(
    WORKSPACE_ROOT / "neural_field_ego" / "outputs" / "real_depth_v1_mixed_replay_grad_r4v2" / "best.pt"
)
DEFAULT_NEURAL_CONFIG = str(WORKSPACE_ROOT / "neural_field_ego" / "configs" / "train_replacement_field_real.yaml")


def generate_launch_description():
    drone_id = LaunchConfiguration("drone_id", default="0")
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
    neural_guidance_publish_penalty_floor = LaunchConfiguration(
        "neural_guidance_publish_penalty_floor", default="1e-6"
    )
    neural_guidance_support_radius = LaunchConfiguration("neural_guidance_support_radius", default="0.55")
    neural_guidance_min_index_separation = LaunchConfiguration(
        "neural_guidance_min_index_separation", default="2"
    )

    bridge_node = Node(
        package="learning_frontend",
        executable="ego_bridge",
        name=["drone_", drone_id, "_ego_bridge"],
        output="screen",
        remappings=[
            ("planning/bspline", ["drone_", drone_id, "_planning/bspline"]),
            ("reference_path", ["drone_", drone_id, "_learning/reference_path"]),
            ("optimizer_query_path", ["drone_", drone_id, "_learning/optimizer_query_path"]),
            ("plan_available", ["drone_", drone_id, "_learning/plan_available"]),
        ],
        parameters=[{"sample_dt": 0.05}, {"path_frame": "world"}, {"optimizer_query_interior_only": True}],
    )

    recorder_node = Node(
        package="learning_frontend",
        executable="data_recorder_node",
        name=["drone_", drone_id, "_data_recorder"],
        output="screen",
        condition=IfCondition(enable_data_recording),
        remappings=[
            ("depth", ["drone_", drone_id, "_pcl_render_node/depth"]),
            ("odom", ["drone_", drone_id, "_visual_slam/odom"]),
            ("camera_pose", ["drone_", drone_id, "_pcl_render_node/camera_pose"]),
            ("cloud", ["drone_", drone_id, "_pcl_render_node/cloud"]),
            ("reference_path", ["drone_", drone_id, "_learning/reference_path"]),
            ("optimizer_query_path", ["drone_", drone_id, "_learning/optimizer_query_path"]),
            ("classic_field_samples", ["drone_", drone_id, "_learning/classic_field_samples"]),
        ],
        parameters=[
            {"output_root": record_output_root},
            {"run_name": record_run_name},
            {"max_frames": record_max_frames},
            {"require_depth": record_require_depth},
            {"require_plan_success": record_require_plan_success},
            {"save_every_n_frames": record_save_every_n_frames},
        ],
    )

    neural_monitor_node = Node(
        package="learning_frontend",
        executable="neural_cost_monitor",
        name=["drone_", drone_id, "_neural_cost_monitor"],
        output="screen",
        condition=IfCondition(enable_neural_monitor),
        remappings=[
            ("depth", ["drone_", drone_id, "_pcl_render_node/depth"]),
            ("odom", ["drone_", drone_id, "_visual_slam/odom"]),
            ("cloud", ["drone_", drone_id, "_pcl_render_node/cloud"]),
            ("reference_path", ["drone_", drone_id, "_learning/reference_path"]),
            ("optimizer_query_path", ["drone_", drone_id, "_learning/optimizer_query_path"]),
            ("classic_field_samples", ["drone_", drone_id, "_learning/classic_field_samples"]),
            ("neural_obstacle_cost", ["drone_", drone_id, "_learning/neural_obstacle_cost"]),
            ("neural_field_samples", ["drone_", drone_id, "_learning/neural_field_samples"]),
            ("query_distance_field", ["drone_", drone_id, "_learning/query_distance_field"]),
            ("neural_clearance", ["drone_", drone_id, "_learning/neural_clearance"]),
            ("neural_penalty", ["drone_", drone_id, "_learning/neural_penalty"]),
            ("neural_pointwise_gradient", ["drone_", drone_id, "_learning/neural_pointwise_gradient"]),
            ("neural_active_points", ["drone_", drone_id, "_learning/neural_active_points"]),
            ("classic_pointwise_gradient", ["drone_", drone_id, "_learning/classic_pointwise_gradient"]),
            ("classic_active_points", ["drone_", drone_id, "_learning/classic_active_points"]),
        ],
        parameters=[
            {"checkpoint_path": neural_checkpoint_path},
            {"config_path": neural_config_path},
            {"safe_margin": neural_safe_margin},
            {"max_cloud_points": neural_max_cloud_points},
            {"path_stride": neural_path_stride},
            {"gradient_scale": neural_gradient_scale},
            {"prefer_optimizer_query_path": True},
            {"optimizer_query_wait_sec": neural_optimizer_query_wait_sec},
            {"max_guidance_samples": neural_max_guidance_samples},
            {"guidance_publish_penalty_floor": neural_guidance_publish_penalty_floor},
            {"guidance_support_radius": neural_guidance_support_radius},
            {"guidance_min_index_separation": neural_guidance_min_index_separation},
        ],
    )

    ld = LaunchDescription()
    ld.add_action(DeclareLaunchArgument("drone_id", default_value=drone_id))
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
    ld.add_action(
        DeclareLaunchArgument("neural_optimizer_query_wait_sec", default_value=neural_optimizer_query_wait_sec)
    )
    ld.add_action(DeclareLaunchArgument("neural_max_guidance_samples", default_value=neural_max_guidance_samples))
    ld.add_action(
        DeclareLaunchArgument(
            "neural_guidance_publish_penalty_floor",
            default_value=neural_guidance_publish_penalty_floor,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "neural_guidance_support_radius",
            default_value=neural_guidance_support_radius,
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "neural_guidance_min_index_separation",
            default_value=neural_guidance_min_index_separation,
        )
    )
    ld.add_action(bridge_node)
    ld.add_action(recorder_node)
    ld.add_action(neural_monitor_node)
    return ld

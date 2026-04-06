import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    drone_id = LaunchConfiguration("drone_id", default="0")
    rviz_config = LaunchConfiguration(
        "rviz_config",
        default=os.path.join(get_package_share_directory("learning_frontend"), "config", "neural_ego.rviz"),
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="neural_ego_rviz",
        output="screen",
        arguments=["--display-config", rviz_config],
        remappings=[
            ("/drone_0_pcl_render_node/cloud", ["/drone_", drone_id, "_pcl_render_node/cloud"]),
            ("/drone_0_learning/reference_path", ["/drone_", drone_id, "_learning/reference_path"]),
            ("/drone_0_learning/optimizer_query_path", ["/drone_", drone_id, "_learning/optimizer_query_path"]),
            ("/drone_0_learning/neural_active_points", ["/drone_", drone_id, "_learning/neural_active_points"]),
            ("/drone_0_learning/neural_pointwise_gradient", ["/drone_", drone_id, "_learning/neural_pointwise_gradient"]),
            ("/drone_0_learning/classic_active_points", ["/drone_", drone_id, "_learning/classic_active_points"]),
            ("/drone_0_learning/classic_pointwise_gradient", ["/drone_", drone_id, "_learning/classic_pointwise_gradient"]),
            ("/drone_0_vis/path", ["/drone_", drone_id, "_vis/path"]),
            ("/drone_0_plan_vis/optimal_list", ["/drone_", drone_id, "_plan_vis/optimal_list"]),
        ],
    )

    ld = LaunchDescription()
    ld.add_action(DeclareLaunchArgument("drone_id", default_value=drone_id))
    ld.add_action(DeclareLaunchArgument("rviz_config", default_value=rviz_config))
    ld.add_action(rviz_node)
    return ld

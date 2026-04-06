cmake_minimum_required(VERSION 3.8)
project(learning_frontend)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(traj_utils REQUIRED)
find_package(bspline_opt REQUIRED)
find_package(Eigen3 REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/BatchDistanceFieldQuery.srv"
  DEPENDENCIES geometry_msgs
)

add_library(learning_frontend_common SHARED
  src/guiding_path_builder.cpp
)
target_include_directories(learning_frontend_common PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(learning_frontend_common Eigen3::Eigen)
ament_target_dependencies(learning_frontend_common
  rclcpp
  nav_msgs
  geometry_msgs
  traj_utils
  bspline_opt
)

add_executable(ego_bridge src/ego_bridge.cpp)
target_link_libraries(ego_bridge learning_frontend_common)
ament_target_dependencies(ego_bridge
  rclcpp
  nav_msgs
  geometry_msgs
  std_msgs
  traj_utils
  bspline_opt
)

install(
  TARGETS learning_frontend_common
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(
  TARGETS ego_bridge
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include/
)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
)

install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}/
)

install(
  PROGRAMS
    scripts/compare_guidance_directions.py
    scripts/capture_neural_overlay.py
    scripts/capture_neural_storyboard.py
    scripts/compose_run_storyboard.py
    scripts/data_recorder_node
    scripts/extract_labels.py
    scripts/mine_planner_hard_cases.py
    scripts/neural_cost_monitor
    scripts/run_depth_data_pipeline.sh
    scripts/run_planner_hardcase_data_pipeline.sh
    scripts/sweep_indexed_guidance.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_libraries(learning_frontend_common)
ament_export_dependencies(rosidl_default_runtime)
ament_package()

cmake_minimum_required(VERSION 3.8)
project(ego_planner)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

add_compile_options(-Wall -O3 -g)

option(EGO_PLANNER_ENABLE_TORCH "Link ego_planner against libtorch when bspline_opt uses torch runtime" OFF)
set(EGO_PLANNER_TORCH_DIR "" CACHE PATH "Path to Torch CMake package config directory for ego_planner")

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(quadrotor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(plan_env REQUIRED)
find_package(path_searching REQUIRED)
find_package(bspline_opt REQUIRED)
find_package(traj_utils REQUIRED COMPONENTS traj_utils_lib)
find_package(learning_frontend REQUIRED)
find_package(cv_bridge REQUIRED)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(CURL REQUIRED)

set(EGO_PLANNER_HAS_TORCH FALSE)
if(EGO_PLANNER_ENABLE_TORCH)
  if(EGO_PLANNER_TORCH_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${EGO_PLANNER_TORCH_DIR}")
  endif()
  find_package(Torch QUIET)
  if(Torch_FOUND)
    set(EGO_PLANNER_HAS_TORCH TRUE)
    message(STATUS "ego_planner: libtorch linkage enabled via ${Torch_DIR}")
  else()
    message(WARNING "ego_planner: EGO_PLANNER_ENABLE_TORCH=ON but Torch was not found. Building without libtorch linkage.")
  endif()
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

include_directories(
  include
  SYSTEM
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)

add_executable(ego_planner_node
  src/ego_planner_node.cpp 
  src/ego_replan_fsm.cpp
  src/planner_manager.cpp
)

# target_link_libraries(ego_planner_node
#   traj_utils_lib
# )

ament_target_dependencies(ego_planner_node 
                          rclcpp std_msgs nav_msgs visualization_msgs 
                          geometry_msgs quadrotor_msgs 
                          plan_env path_searching 
                          bspline_opt traj_utils learning_frontend
                          cv_bridge pcl_conversions )

find_library(TRAJ_UTILS_LIB traj_utils_lib PATHS ${traj_utils_LIBRARY_DIRS})

target_link_libraries(ego_planner_node
    ${TRAJ_UTILS_LIB}
    CURL::libcurl
)

if(EGO_PLANNER_HAS_TORCH)
  target_link_libraries(ego_planner_node ${TORCH_LIBRARIES})
  target_include_directories(ego_planner_node SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
  separate_arguments(EGO_PLANNER_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(ego_planner_node PRIVATE ${EGO_PLANNER_TORCH_CXX_FLAGS})
endif()

add_executable(traj_server src/traj_server.cpp)

ament_target_dependencies(traj_server 
                          rclcpp std_msgs nav_msgs 
                          visualization_msgs geometry_msgs 
                          quadrotor_msgs plan_env 
                          path_searching bspline_opt 
                          traj_utils cv_bridge pcl_conversions)

target_link_libraries(traj_server
    CURL::libcurl
)

if(EGO_PLANNER_HAS_TORCH)
  target_link_libraries(traj_server ${TORCH_LIBRARIES})
  target_include_directories(traj_server SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
  separate_arguments(EGO_PLANNER_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(traj_server PRIVATE ${EGO_PLANNER_TORCH_CXX_FLAGS})
endif()

# Install targets
install(
  TARGETS ego_planner_node traj_server
  DESTINATION lib/${PROJECT_NAME}
)

# 安装 launch 文件
install(
  DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

ament_package()

cmake_minimum_required(VERSION 3.8)
project(bspline_opt)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE "Release")

add_compile_options(-Wall -O3 -g)

option(BSPLINE_OPT_ENABLE_TORCH "Enable libtorch-backed neural field runtime scaffolding" OFF)
set(BSPLINE_OPT_TORCH_DIR "" CACHE PATH "Path to Torch CMake package config directory")

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(plan_env REQUIRED)
find_package(traj_utils REQUIRED)
find_package(path_searching REQUIRED)

find_package(PCL REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(Eigen3 REQUIRED)

set(BSPLINE_OPT_HAS_TORCH FALSE)
if(BSPLINE_OPT_ENABLE_TORCH)
  if(BSPLINE_OPT_TORCH_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${BSPLINE_OPT_TORCH_DIR}")
  endif()
  find_package(Torch QUIET)
  if(Torch_FOUND)
    set(BSPLINE_OPT_HAS_TORCH TRUE)
    message(STATUS "bspline_opt: libtorch support enabled via ${Torch_DIR}")
  else()
    message(WARNING "bspline_opt: BSPLINE_OPT_ENABLE_TORCH=ON but Torch was not found. Building without libtorch support.")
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
    SYSTEM 
    include 
    ${Eigen3_INCLUDE_DIRS} 
    ${PCL_INCLUDE_DIRS}
)

ament_export_include_directories(include)

add_library( bspline_opt 
    src/uniform_bspline.cpp 
    src/bspline_optimizer.cpp 
    src/gradient_descent_optimizer.cpp
    src/neural_field_runtime.cpp
    )

ament_target_dependencies(bspline_opt 
                          std_msgs visualization_msgs 
                          nav_msgs cv_bridge 
                          rclcpp Eigen3 
                          PCL pcl_conversions 
                          plan_env traj_utils path_searching)

set(BSPLINE_OPT_EXPORTED_LIBRARIES bspline_opt)

if(BSPLINE_OPT_HAS_TORCH)
  set(BSPLINE_OPT_TORCH_LINK_LIBRARIES "")
  get_filename_component(BSPLINE_OPT_TORCH_INSTALL_PREFIX "${Torch_DIR}/../../.." ABSOLUTE)
  set(BSPLINE_OPT_TORCH_LIBRARY_DIR "${BSPLINE_OPT_TORCH_INSTALL_PREFIX}/lib")
  foreach(torch_lib IN LISTS TORCH_LIBRARIES)
    if("${torch_lib}" STREQUAL "torch_library")
      foreach(_torch_placeholder_lib torch torch_cpu torch_cuda)
        unset(_torch_placeholder_path CACHE)
        unset(_torch_placeholder_path)
        find_library(_torch_placeholder_path ${_torch_placeholder_lib}
          PATHS "${BSPLINE_OPT_TORCH_LIBRARY_DIR}"
          NO_DEFAULT_PATH)
        if(_torch_placeholder_path)
          list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${_torch_placeholder_path}")
        endif()
      endforeach()
    elseif("${torch_lib}" STREQUAL "torch_cpu_library")
      unset(_torch_placeholder_path CACHE)
      unset(_torch_placeholder_path)
      find_library(_torch_placeholder_path torch_cpu
        PATHS "${BSPLINE_OPT_TORCH_LIBRARY_DIR}"
        NO_DEFAULT_PATH)
      if(_torch_placeholder_path)
        list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${_torch_placeholder_path}")
      endif()
    elseif("${torch_lib}" STREQUAL "torch_cuda_library")
      unset(_torch_placeholder_path CACHE)
      unset(_torch_placeholder_path)
      find_library(_torch_placeholder_path torch_cuda
        PATHS "${BSPLINE_OPT_TORCH_LIBRARY_DIR}"
        NO_DEFAULT_PATH)
      if(_torch_placeholder_path)
        list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${_torch_placeholder_path}")
      endif()
    elseif(TARGET "${torch_lib}")
      set(_torch_lib_location "")
      foreach(_torch_prop IMPORTED_LOCATION_RELEASE IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_DEBUG IMPORTED_LOCATION)
        get_target_property(_torch_candidate "${torch_lib}" ${_torch_prop})
        if(_torch_candidate)
          set(_torch_lib_location "${_torch_candidate}")
          break()
        endif()
      endforeach()
      if(_torch_lib_location)
        list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${_torch_lib_location}")
      else()
        list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${torch_lib}")
      endif()
    else()
      list(APPEND BSPLINE_OPT_TORCH_LINK_LIBRARIES "${torch_lib}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES BSPLINE_OPT_TORCH_LINK_LIBRARIES)

  target_link_libraries(bspline_opt ${BSPLINE_OPT_TORCH_LINK_LIBRARIES})
  target_compile_definitions(bspline_opt PRIVATE BSPLINE_OPT_WITH_TORCH=1)
  target_include_directories(bspline_opt SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
  separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(bspline_opt PRIVATE ${TORCH_CXX_FLAGS_LIST})
  list(APPEND BSPLINE_OPT_EXPORTED_LIBRARIES ${BSPLINE_OPT_TORCH_LINK_LIBRARIES})
endif()


install(TARGETS bspline_opt
  EXPORT export_bspline_opt
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION include/${PROJECT_NAME}
)

ament_export_libraries(${BSPLINE_OPT_EXPORTED_LIBRARIES})
ament_export_targets(export_bspline_opt HAS_LIBRARY_TARGET)

ament_package()

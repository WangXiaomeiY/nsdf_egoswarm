#pragma once

#include <nav_msgs/msg/path.hpp>
#include <traj_utils/msg/bspline.hpp>

namespace learning_frontend
{

class GuidingPathBuilder
{
public:
  nav_msgs::msg::Path buildPath(
      const traj_utils::msg::Bspline & msg,
      double sample_dt,
      const std::string & frame_id = "world") const;

  nav_msgs::msg::Path buildControlPointPath(
      const traj_utils::msg::Bspline & msg,
      const std::string & frame_id = "world",
      bool interior_only = true) const;
};

}  // namespace learning_frontend

#include "learning_frontend/guiding_path_builder.hpp"

#include <bspline_opt/uniform_bspline.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

namespace learning_frontend
{

nav_msgs::msg::Path GuidingPathBuilder::buildPath(
    const traj_utils::msg::Bspline & msg,
    double sample_dt,
    const std::string & frame_id) const
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame_id;
  path.header.stamp = msg.start_time;

  if (msg.pos_pts.empty() || msg.knots.empty())
  {
    return path;
  }

  Eigen::MatrixXd pos_pts(3, msg.pos_pts.size());
  for (size_t idx = 0; idx < msg.pos_pts.size(); ++idx)
  {
    pos_pts(0, idx) = msg.pos_pts[idx].x;
    pos_pts(1, idx) = msg.pos_pts[idx].y;
    pos_pts(2, idx) = msg.pos_pts[idx].z;
  }

  Eigen::VectorXd knots(msg.knots.size());
  for (size_t idx = 0; idx < msg.knots.size(); ++idx)
  {
    knots(idx) = msg.knots[idx];
  }

  ego_planner::UniformBspline pos_traj(pos_pts, msg.order, 0.1);
  pos_traj.setKnot(knots);

  const double duration = pos_traj.getTimeSum();
  const double dt = std::max(sample_dt, 0.01);

  rclcpp::Time start_time(msg.start_time);
  for (double t = 0.0; t <= duration + 1.0e-6; t += dt)
  {
    const Eigen::Vector3d pos = pos_traj.evaluateDeBoorT(std::min(t, duration));
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = frame_id;
    pose.header.stamp = (start_time + rclcpp::Duration::from_seconds(t));
    pose.pose.position.x = pos.x();
    pose.pose.position.y = pos.y();
    pose.pose.position.z = pos.z();
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }

  return path;
}

nav_msgs::msg::Path GuidingPathBuilder::buildControlPointPath(
    const traj_utils::msg::Bspline & msg,
    const std::string & frame_id,
    bool interior_only) const
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame_id;
  path.header.stamp = msg.start_time;

  if (msg.pos_pts.empty())
  {
    return path;
  }

  size_t start_idx = 0;
  size_t end_idx = msg.pos_pts.size();
  if (interior_only && msg.pos_pts.size() > static_cast<size_t>(2 * msg.order))
  {
    start_idx = static_cast<size_t>(msg.order);
    end_idx = msg.pos_pts.size() - static_cast<size_t>(msg.order);
  }

  for (size_t idx = start_idx; idx < end_idx; ++idx)
  {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = frame_id;
    pose.header.stamp = msg.start_time;
    pose.pose.position = msg.pos_pts[idx];
    pose.pose.orientation.w = 1.0;
    path.poses.push_back(pose);
  }

  return path;
}

}  // namespace learning_frontend

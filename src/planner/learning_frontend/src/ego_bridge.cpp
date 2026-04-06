#include "learning_frontend/guiding_path_builder.hpp"

#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <traj_utils/msg/bspline.hpp>

namespace learning_frontend
{

class EgoBridgeNode : public rclcpp::Node
{
public:
  EgoBridgeNode()
  : Node("ego_bridge")
  {
    sample_dt_ = this->declare_parameter("sample_dt", 0.05);
    path_frame_ = this->declare_parameter<std::string>("path_frame", "world");
    optimizer_query_interior_only_ = this->declare_parameter("optimizer_query_interior_only", true);

    reference_path_pub_ = this->create_publisher<nav_msgs::msg::Path>("reference_path", 10);
    optimizer_query_path_pub_ = this->create_publisher<nav_msgs::msg::Path>("optimizer_query_path", 10);
    plan_available_pub_ = this->create_publisher<std_msgs::msg::Bool>("plan_available", 10);

    bspline_sub_ = this->create_subscription<traj_utils::msg::Bspline>(
        "planning/bspline",
        10,
        std::bind(&EgoBridgeNode::handleBspline, this, std::placeholders::_1));
  }

private:
  void handleBspline(const traj_utils::msg::Bspline::SharedPtr msg)
  {
    const nav_msgs::msg::Path path = builder_.buildPath(*msg, sample_dt_, path_frame_);
    const nav_msgs::msg::Path optimizer_query_path =
        builder_.buildControlPointPath(*msg, path_frame_, optimizer_query_interior_only_);
    optimizer_query_path_pub_->publish(optimizer_query_path);
    reference_path_pub_->publish(path);

    std_msgs::msg::Bool ready;
    ready.data = !path.poses.empty();
    plan_available_pub_->publish(ready);
  }

  GuidingPathBuilder builder_;
  double sample_dt_{0.05};
  std::string path_frame_;
  bool optimizer_query_interior_only_{true};
  rclcpp::Subscription<traj_utils::msg::Bspline>::SharedPtr bspline_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr reference_path_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr optimizer_query_path_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr plan_available_pub_;
};

}  // namespace learning_frontend

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<learning_frontend::EgoBridgeNode>());
  rclcpp::shutdown();
  return 0;
}

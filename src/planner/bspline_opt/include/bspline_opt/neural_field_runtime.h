#ifndef _NEURAL_FIELD_RUNTIME_H_
#define _NEURAL_FIELD_RUNTIME_H_

#include <Eigen/Eigen>
#include <rclcpp/rclcpp.hpp>

#include <memory>
#include <string>
#include <vector>

namespace ego_planner
{

  struct NeuralFieldQueryResult
  {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    std::vector<double> distances;
    std::vector<double> supports;
    std::vector<Eigen::Vector3d> gradients;
  };

  class NeuralFieldRuntime
  {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    NeuralFieldRuntime();
    ~NeuralFieldRuntime();

    bool configure(rclcpp::Node::SharedPtr node,
                   const std::string &backend,
                   const std::string &checkpoint_path);
    bool available() const;
    bool enabled() const;
    const std::string &backend() const;
    const std::string &checkpointPath() const;
    std::string statusSummary() const;
    void setLatent(const std::vector<float> &latent);
    bool hasLatent() const;

    bool queryDistanceGradientSupport(const Eigen::MatrixXd &body_points,
                                      NeuralFieldQueryResult &result) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool enabled_{false};
    bool available_{false};
    std::string backend_{"none"};
    std::string checkpoint_path_;
    std::vector<float> latent_;
  };

} // namespace ego_planner

#endif

#include "bspline_opt/neural_field_runtime.h"

#include <filesystem>
#include <limits>
#include <sstream>

#ifdef BSPLINE_OPT_WITH_TORCH
#include <torch/script.h>
#include <torch/torch.h>
#endif

namespace ego_planner
{

  struct NeuralFieldRuntime::Impl
  {
#ifdef BSPLINE_OPT_WITH_TORCH
    torch::jit::script::Module module;
#endif
  };

  NeuralFieldRuntime::NeuralFieldRuntime() : impl_(std::make_unique<Impl>()) {}

  NeuralFieldRuntime::~NeuralFieldRuntime() = default;

  bool NeuralFieldRuntime::configure(rclcpp::Node::SharedPtr node,
                                     const std::string &backend,
                                     const std::string &checkpoint_path)
  {
    backend_ = backend;
    checkpoint_path_ = checkpoint_path;
    enabled_ = backend_ != "none";
    available_ = false;
    latent_.clear();

    if (!enabled_)
    {
      return false;
    }

    const bool backend_supported =
#ifdef BSPLINE_OPT_WITH_TORCH
        backend_ == "torchscript_query";
#else
        false;
#endif

    if (!backend_supported)
    {
      if (node)
      {
        RCLCPP_WARN(node->get_logger(),
                    "NeuralFieldRuntime backend='%s' requested but this bspline_opt build does not provide it.",
                    backend_.c_str());
      }
      return false;
    }

    if (checkpoint_path_.empty())
    {
      if (node)
      {
        RCLCPP_WARN(node->get_logger(),
                    "NeuralFieldRuntime backend='%s' requested without artifact path.",
                    backend_.c_str());
      }
      return false;
    }

    if (!std::filesystem::exists(checkpoint_path_))
    {
      if (node)
      {
        RCLCPP_WARN(node->get_logger(),
                    "NeuralFieldRuntime artifact path does not exist: %s",
                    checkpoint_path_.c_str());
      }
      return false;
    }

#ifdef BSPLINE_OPT_WITH_TORCH
    try
    {
      impl_->module = torch::jit::load(checkpoint_path_);
      impl_->module.eval();
      available_ = true;
    }
    catch (const c10::Error &error)
    {
      if (node)
      {
        RCLCPP_ERROR(node->get_logger(),
                     "Failed to load TorchScript query module '%s': %s",
                     checkpoint_path_.c_str(),
                     error.what_without_backtrace());
      }
      available_ = false;
      return false;
    }
#endif

    if (node)
    {
      RCLCPP_INFO(node->get_logger(),
                  "NeuralFieldRuntime ready backend=%s artifact=%s",
                  backend_.c_str(),
                  checkpoint_path_.c_str());
    }
    return true;
  }

  bool NeuralFieldRuntime::available() const { return available_; }

  bool NeuralFieldRuntime::enabled() const { return enabled_; }

  const std::string &NeuralFieldRuntime::backend() const { return backend_; }

  const std::string &NeuralFieldRuntime::checkpointPath() const { return checkpoint_path_; }

  std::string NeuralFieldRuntime::statusSummary() const
  {
    std::ostringstream oss;
    oss << "backend=" << backend_ << ", enabled=" << (enabled_ ? "true" : "false")
        << ", available=" << (available_ ? "true" : "false")
        << ", latent_ready=" << (!latent_.empty() ? "true" : "false");
    if (!checkpoint_path_.empty())
    {
      oss << ", artifact=" << checkpoint_path_;
    }
    return oss.str();
  }

  void NeuralFieldRuntime::setLatent(const std::vector<float> &latent) { latent_ = latent; }

  bool NeuralFieldRuntime::hasLatent() const { return !latent_.empty(); }

  bool NeuralFieldRuntime::queryDistanceGradientSupport(const Eigen::MatrixXd &body_points,
                                                        NeuralFieldQueryResult &result) const
  {
    result.distances.clear();
    result.supports.clear();
    result.gradients.clear();

    if (!available_ || body_points.rows() != 3 || body_points.cols() <= 0 || latent_.empty())
    {
      return false;
    }

#ifndef BSPLINE_OPT_WITH_TORCH
    return false;
#else
    const int sample_count = static_cast<int>(body_points.cols());
    const int latent_dim = static_cast<int>(latent_.size());

    torch::Tensor latent_tensor = torch::from_blob(
                                      const_cast<float *>(latent_.data()),
                                      {1, latent_dim},
                                      torch::TensorOptions().dtype(torch::kFloat32))
                                      .clone();

    std::vector<float> points_storage;
    points_storage.reserve(static_cast<size_t>(sample_count) * 3);
    for (int col = 0; col < sample_count; ++col)
    {
      points_storage.push_back(static_cast<float>(body_points(0, col)));
      points_storage.push_back(static_cast<float>(body_points(1, col)));
      points_storage.push_back(static_cast<float>(body_points(2, col)));
    }

    torch::Tensor points_tensor = torch::from_blob(
                                      points_storage.data(),
                                      {1, sample_count, 3},
                                      torch::TensorOptions().dtype(torch::kFloat32))
                                      .clone()
                                      .set_requires_grad(true);

    std::vector<torch::jit::IValue> inputs;
    inputs.emplace_back(latent_tensor);
    inputs.emplace_back(points_tensor);

    c10::IValue output = impl_->module.forward(inputs);
    auto tuple_ptr = output.toTuple();
    if (!tuple_ptr || tuple_ptr->elements().size() != 2)
    {
      return false;
    }

    torch::Tensor distances_tensor = tuple_ptr->elements()[0].toTensor();
    torch::Tensor supports_tensor = tuple_ptr->elements()[1].toTensor();
    torch::Tensor grad_outputs = torch::ones_like(distances_tensor);
    std::vector<torch::Tensor> grads = torch::autograd::grad({distances_tensor},
                                                             {points_tensor},
                                                             {grad_outputs},
                                                             true,
                                                             false,
                                                             false);
    if (grads.empty())
    {
      return false;
    }

    torch::Tensor gradients_tensor = grads.front();

    distances_tensor = distances_tensor.detach().cpu().reshape({sample_count});
    supports_tensor = supports_tensor.detach().cpu().reshape({sample_count});
    gradients_tensor = gradients_tensor.detach().cpu().reshape({sample_count, 3});

    result.distances.resize(static_cast<size_t>(sample_count));
    result.supports.resize(static_cast<size_t>(sample_count));
    result.gradients.resize(static_cast<size_t>(sample_count));

    for (int i = 0; i < sample_count; ++i)
    {
      result.distances[static_cast<size_t>(i)] = distances_tensor[i].item<double>();
      result.supports[static_cast<size_t>(i)] = supports_tensor[i].item<double>();
      result.gradients[static_cast<size_t>(i)] = Eigen::Vector3d(
          gradients_tensor[i][0].item<double>(),
          gradients_tensor[i][1].item<double>(),
          gradients_tensor[i][2].item<double>());
    }

    return true;
#endif
  }

} // namespace ego_planner

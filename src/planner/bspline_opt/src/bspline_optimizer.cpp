#include "bspline_opt/bspline_optimizer.h"
#include "bspline_opt/gradient_descent_optimizer.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
  int findKnotSpan(const Eigen::VectorXd &knot, const int num_ctrl_points, const int degree, const double u)
  {
    const int n = num_ctrl_points - 1;
    if (n < degree)
    {
      return degree;
    }

    if (u >= knot(n + 1))
    {
      return n;
    }
    if (u <= knot(degree))
    {
      return degree;
    }

    int low = degree;
    int high = n + 1;
    int mid = (low + high) / 2;
    while (u < knot(mid) || u >= knot(mid + 1))
    {
      if (u < knot(mid))
      {
        high = mid;
      }
      else
      {
        low = mid;
      }
      mid = (low + high) / 2;
    }
    return mid;
  }

  std::vector<double> evaluateNonZeroBasis(const Eigen::VectorXd &knot, const int span, const int degree, const double u)
  {
    std::vector<double> basis(static_cast<size_t>(degree + 1), 0.0);
    std::vector<double> left(static_cast<size_t>(degree + 1), 0.0);
    std::vector<double> right(static_cast<size_t>(degree + 1), 0.0);
    basis[0] = 1.0;

    for (int j = 1; j <= degree; ++j)
    {
      left[static_cast<size_t>(j)] = u - knot(span + 1 - j);
      right[static_cast<size_t>(j)] = knot(span + j) - u;
      double saved = 0.0;
      for (int r = 0; r < j; ++r)
      {
        const double denom = right[static_cast<size_t>(r + 1)] + left[static_cast<size_t>(j - r)];
        const double temp = denom > 1.0e-9 ? basis[static_cast<size_t>(r)] / denom : 0.0;
        basis[static_cast<size_t>(r)] = saved + right[static_cast<size_t>(r + 1)] * temp;
        saved = left[static_cast<size_t>(j - r)] * temp;
      }
      basis[static_cast<size_t>(j)] = saved;
    }

    return basis;
  }

  double softCapValue(const double value, const double cap)
  {
    if (cap <= 1.0e-6)
    {
      return value;
    }

    return cap * std::tanh(value / cap);
  }

  double softCapSlope(const double value, const double cap)
  {
    if (cap <= 1.0e-6)
    {
      return 1.0;
    }

    const double ratio = std::tanh(value / cap);
    return 1.0 - ratio * ratio;
  }

  Eigen::Vector3d smoothCapGradient(const Eigen::Vector3d &gradient, const double cap)
  {
    if (cap <= 1.0e-6)
    {
      return gradient;
    }

    const double norm = gradient.norm();
    if (norm <= 1.0e-9)
    {
      return gradient;
    }

    const double capped_norm = cap * std::tanh(norm / cap);
    return gradient * (capped_norm / norm);
  }

  double softCapAggregateScale(const double total_weight, const double cap)
  {
    if (cap <= 1.0e-6 || total_weight <= 1.0e-9)
    {
      return 1.0;
    }

    const double ratio = total_weight / cap;
    return ratio <= 1.0e-9 ? 1.0 : std::tanh(ratio) / ratio;
  }

  double smoothStep01(double value)
  {
    value = std::clamp(value, 0.0, 1.0);
    return value * value * (3.0 - 2.0 * value);
  }
} // namespace
// using namespace std;

namespace ego_planner
{

  void BsplineOptimizer::setParam(rclcpp::Node::SharedPtr node)
  {
    if (!neural_field_runtime_)
    {
      neural_field_runtime_ = std::make_unique<NeuralFieldRuntime>();
    }

    node->declare_parameter("optimization/lambda_smooth", -1.0);
    node->declare_parameter("optimization/lambda_collision", -1.0);
    node->declare_parameter("optimization/lambda_feasibility", -1.0);
    node->declare_parameter("optimization/lambda_fitness", -1.0);
    node->declare_parameter("optimization/use_neural_guidance", false);
    node->declare_parameter("optimization/use_neural_obstacle_oracle", false);
    node->declare_parameter("optimization/use_direct_neural_obstacle_term", false);
    node->declare_parameter("optimization/use_indexed_neural_guidance", false);
    node->declare_parameter("optimization/direct_neural_runtime_backend", std::string("none"));
    node->declare_parameter("optimization/direct_neural_checkpoint_path", std::string(""));
    node->declare_parameter("optimization/direct_neural_query_dt", 0.08);
    node->declare_parameter("optimization/direct_neural_max_samples", 48);
    node->declare_parameter("optimization/direct_neural_time_sample_scale", 1.0);
    node->declare_parameter("optimization/direct_neural_weight_scale", 0.4);
    node->declare_parameter("optimization/direct_neural_reliability_penalty", 0.7);
    node->declare_parameter("optimization/direct_neural_support_target", 0.6);
    node->declare_parameter("optimization/direct_neural_support_gain", 8.0);
    node->declare_parameter("optimization/direct_neural_distance_gate", 0.8);
    node->declare_parameter("optimization/direct_neural_distance_gate_scale", 0.12);
    node->declare_parameter("optimization/direct_neural_error_soft_cap", 0.3);
    node->declare_parameter("optimization/direct_neural_gradient_cap", 0.6);
    node->declare_parameter("optimization/direct_neural_trajectory_smoothing", 0.5);
    node->declare_parameter("optimization/direct_neural_trajectory_weight_soft_cap", 0.0);
    node->declare_parameter("optimization/direct_neural_tail_weight_scale", 1.0);
    node->declare_parameter("optimization/direct_neural_gradient_consistency_target", 0.0);
    node->declare_parameter("optimization/direct_neural_gradient_consistency_min_scale", 1.0);
    node->declare_parameter("optimization/direct_neural_lbfgs_step_bound", 0.0);
    node->declare_parameter("optimization/direct_neural_lbfgs_mem_size", 16);
    node->declare_parameter("optimization/direct_neural_lbfgs_g_epsilon", 0.01);
    node->declare_parameter("optimization/direct_neural_lbfgs_f_dec_coeff", 1.0e-4);
    node->declare_parameter("optimization/direct_neural_lbfgs_curvature_coeff", 0.7);
    node->declare_parameter("optimization/direct_neural_lbfgs_max_linesearch", 80);
    node->declare_parameter("optimization/direct_neural_solver_retry_scale", 0.5);
    node->declare_parameter("optimization/direct_neural_solver_retry_attempts", 0);
    node->declare_parameter("optimization/direct_neural_warmup_initial_scale", 0.7);
    node->declare_parameter("optimization/direct_neural_warmup_iterations", 4);
    node->declare_parameter("optimization/direct_neural_restart_warmup_rounds", 1);
    node->declare_parameter("optimization/lambda_neural_guidance", 0.03);
    node->declare_parameter("optimization/indexed_neural_guidance_weight_scale", 0.35);
    node->declare_parameter("optimization/indexed_guidance_max_alignment_distance", 0.3);
    node->declare_parameter("optimization/indexed_guidance_min_penalty", 0.03);
    node->declare_parameter("optimization/indexed_guidance_max_distance_gap", 0.2);
    node->declare_parameter("optimization/neural_guidance_max_sample_distance", 0.6);
    node->declare_parameter("optimization/neural_guidance_min_penalty", 1.0e-2);
    node->declare_parameter("optimization/neural_guidance_penalty_cap", 0.03);
    node->declare_parameter("optimization/neural_guidance_softness", 0.15);
    node->declare_parameter("optimization/neural_guidance_query_distance_scale", 0.35);
    node->declare_parameter("optimization/neural_guidance_max_dist_err", 0.35);
    node->declare_parameter("optimization/neural_obstacle_min_support", 0.5);
    node->declare_parameter("optimization/neural_obstacle_clearance", 0.2);
    node->declare_parameter("optimization/neural_oracle_max_restart_nums", 6);
    node->declare_parameter("optimization/neural_oracle_precondition_iterations", 5);
    node->declare_parameter("optimization/neural_oracle_precondition_margin", 0.08);
    node->declare_parameter("optimization/neural_oracle_precondition_max_step", 0.35);
    node->declare_parameter("optimization/neural_oracle_neighbor_spread", 0.45);

    node->declare_parameter("optimization/dist0", -1.0);
    node->declare_parameter("optimization/swarm_clearance", -1.0);
    node->declare_parameter("optimization/max_vel", -1.0);
    node->declare_parameter("optimization/max_acc", -1.0);

    node->declare_parameter("optimization/order", 3);

    node->get_parameter("optimization/lambda_smooth", lambda1_);
    node->get_parameter("optimization/lambda_collision", lambda2_);
    node->get_parameter("optimization/lambda_feasibility", lambda3_);
    node->get_parameter("optimization/lambda_fitness", lambda4_);
    node->get_parameter("optimization/use_neural_guidance", use_neural_guidance_);
    node->get_parameter("optimization/use_neural_obstacle_oracle", use_neural_obstacle_oracle_);
    node->get_parameter("optimization/use_direct_neural_obstacle_term", use_direct_neural_obstacle_term_);
    node->get_parameter("optimization/use_indexed_neural_guidance", use_indexed_neural_guidance_);
    node->get_parameter("optimization/direct_neural_runtime_backend", direct_neural_runtime_backend_);
    node->get_parameter("optimization/direct_neural_checkpoint_path", direct_neural_checkpoint_path_);
    node->get_parameter("optimization/direct_neural_query_dt", direct_neural_query_dt_);
    node->get_parameter("optimization/direct_neural_max_samples", direct_neural_max_samples_);
    node->get_parameter("optimization/direct_neural_time_sample_scale", direct_neural_time_sample_scale_);
    node->get_parameter("optimization/direct_neural_weight_scale", direct_neural_weight_scale_);
    node->get_parameter("optimization/direct_neural_reliability_penalty", direct_neural_reliability_penalty_);
    node->get_parameter("optimization/direct_neural_support_target", direct_neural_support_target_);
    node->get_parameter("optimization/direct_neural_support_gain", direct_neural_support_gain_);
    node->get_parameter("optimization/direct_neural_distance_gate", direct_neural_distance_gate_);
    node->get_parameter("optimization/direct_neural_distance_gate_scale", direct_neural_distance_gate_scale_);
    node->get_parameter("optimization/direct_neural_error_soft_cap", direct_neural_error_soft_cap_);
    node->get_parameter("optimization/direct_neural_gradient_cap", direct_neural_gradient_cap_);
    node->get_parameter("optimization/direct_neural_trajectory_smoothing", direct_neural_trajectory_smoothing_);
    node->get_parameter("optimization/direct_neural_trajectory_weight_soft_cap", direct_neural_trajectory_weight_soft_cap_);
    node->get_parameter("optimization/direct_neural_tail_weight_scale", direct_neural_tail_weight_scale_);
    node->get_parameter("optimization/direct_neural_gradient_consistency_target", direct_neural_gradient_consistency_target_);
    node->get_parameter("optimization/direct_neural_gradient_consistency_min_scale", direct_neural_gradient_consistency_min_scale_);
    node->get_parameter("optimization/direct_neural_lbfgs_step_bound", direct_neural_lbfgs_step_bound_);
    node->get_parameter("optimization/direct_neural_lbfgs_mem_size", direct_neural_lbfgs_mem_size_);
    node->get_parameter("optimization/direct_neural_lbfgs_g_epsilon", direct_neural_lbfgs_g_epsilon_);
    node->get_parameter("optimization/direct_neural_lbfgs_f_dec_coeff", direct_neural_lbfgs_f_dec_coeff_);
    node->get_parameter("optimization/direct_neural_lbfgs_curvature_coeff", direct_neural_lbfgs_curvature_coeff_);
    node->get_parameter("optimization/direct_neural_lbfgs_max_linesearch", direct_neural_lbfgs_max_linesearch_);
    node->get_parameter("optimization/direct_neural_solver_retry_scale", direct_neural_solver_retry_scale_);
    node->get_parameter("optimization/direct_neural_solver_retry_attempts", direct_neural_solver_retry_attempts_);
    node->get_parameter("optimization/direct_neural_warmup_initial_scale", direct_neural_warmup_initial_scale_);
    node->get_parameter("optimization/direct_neural_warmup_iterations", direct_neural_warmup_iterations_);
    node->get_parameter("optimization/direct_neural_restart_warmup_rounds", direct_neural_restart_warmup_rounds_);
    node->get_parameter("optimization/lambda_neural_guidance", lambda_neural_guidance_);
    node->get_parameter("optimization/indexed_neural_guidance_weight_scale", indexed_neural_guidance_weight_scale_);
    node->get_parameter("optimization/indexed_guidance_max_alignment_distance", indexed_guidance_max_alignment_distance_);
    node->get_parameter("optimization/indexed_guidance_min_penalty", indexed_guidance_min_penalty_);
    node->get_parameter("optimization/indexed_guidance_max_distance_gap", indexed_guidance_max_distance_gap_);
    node->get_parameter("optimization/neural_guidance_max_sample_distance", neural_guidance_max_sample_distance_);
    node->get_parameter("optimization/neural_guidance_min_penalty", neural_guidance_min_penalty_);
    node->get_parameter("optimization/neural_guidance_penalty_cap", neural_guidance_penalty_cap_);
    node->get_parameter("optimization/neural_guidance_softness", neural_guidance_softness_);
    node->get_parameter("optimization/neural_guidance_query_distance_scale", neural_guidance_query_distance_scale_);
    node->get_parameter("optimization/neural_guidance_max_dist_err", neural_guidance_max_dist_err_);
    node->get_parameter("optimization/neural_obstacle_min_support", neural_obstacle_min_support_);
    node->get_parameter("optimization/neural_obstacle_clearance", neural_obstacle_clearance_);
    node->get_parameter("optimization/neural_oracle_max_restart_nums", neural_oracle_max_restart_nums_);
    node->get_parameter("optimization/neural_oracle_precondition_iterations", neural_oracle_precondition_iterations_);
    node->get_parameter("optimization/neural_oracle_precondition_margin", neural_oracle_precondition_margin_);
    node->get_parameter("optimization/neural_oracle_precondition_max_step", neural_oracle_precondition_max_step_);
    node->get_parameter("optimization/neural_oracle_neighbor_spread", neural_oracle_neighbor_spread_);

    node->get_parameter("optimization/dist0", dist0_);
    node->get_parameter("optimization/swarm_clearance", swarm_clearance_);
    node->get_parameter("optimization/max_vel", max_vel_);
    node->get_parameter("optimization/max_acc", max_acc_);

    node->get_parameter("optimization/order", order_);

    const bool direct_runtime_ready = neural_field_runtime_->configure(
        node,
        direct_neural_runtime_backend_,
        direct_neural_checkpoint_path_);

    if (use_direct_neural_obstacle_term_ && !direct_runtime_ready)
    {
      RCLCPP_WARN(node->get_logger(),
                  "Direct neural obstacle term requested but runtime is unavailable (%s). Falling back to sample-based neural obstacle oracle.",
                  neural_field_runtime_->statusSummary().c_str());
      use_direct_neural_obstacle_term_ = false;
    }

    RCLCPP_INFO(node->get_logger(),
                "BsplineOptimizer neural config: use_oracle=%s use_direct_term=%s runtime_backend=%s runtime_ready=%s query_dt=%.3f max_samples=%d time_sample_scale=%.3f direct_weight=%.3f reliability_penalty=%.3f support_target=%.3f distance_gate=%.3f error_soft_cap=%.3f grad_cap=%.3f traj_smoothing=%.3f traj_weight_soft_cap=%.3f tail_weight_scale=%.3f grad_consistency_target=%.3f grad_consistency_min_scale=%.3f lbfgs_step_bound=%.3f lbfgs_mem_size=%d lbfgs_g_epsilon=%.4f lbfgs_f_dec_coeff=%.6f lbfgs_curv_coeff=%.3f lbfgs_max_linesearch=%d solver_retry_scale=%.3f solver_retry_attempts=%d warmup_initial_scale=%.3f warmup_iters=%d restart_warmup_rounds=%d",
                use_neural_obstacle_oracle_ ? "true" : "false",
                use_direct_neural_obstacle_term_ ? "true" : "false",
                direct_neural_runtime_backend_.c_str(),
                direct_runtime_ready ? "true" : "false",
                direct_neural_query_dt_,
                direct_neural_max_samples_,
                direct_neural_time_sample_scale_,
                direct_neural_weight_scale_,
                direct_neural_reliability_penalty_,
                direct_neural_support_target_,
                direct_neural_distance_gate_,
                direct_neural_error_soft_cap_,
                direct_neural_gradient_cap_,
                direct_neural_trajectory_smoothing_,
                direct_neural_trajectory_weight_soft_cap_,
                direct_neural_tail_weight_scale_,
                direct_neural_gradient_consistency_target_,
                direct_neural_gradient_consistency_min_scale_,
                direct_neural_lbfgs_step_bound_,
                direct_neural_lbfgs_mem_size_,
                direct_neural_lbfgs_g_epsilon_,
                direct_neural_lbfgs_f_dec_coeff_,
                direct_neural_lbfgs_curvature_coeff_,
                direct_neural_lbfgs_max_linesearch_,
                direct_neural_solver_retry_scale_,
                direct_neural_solver_retry_attempts_,
                direct_neural_warmup_initial_scale_,
                direct_neural_warmup_iterations_,
                direct_neural_restart_warmup_rounds_);
  }

  void BsplineOptimizer::setEnvironment(const GridMap::Ptr &map)
  {
    this->grid_map_ = map;
  }

  void BsplineOptimizer::setEnvironment(const GridMap::Ptr &map, const fast_planner::ObjPredictor::Ptr mov_obj)
  {
    this->grid_map_ = map;
    this->moving_objs_ = mov_obj;
  }

  void BsplineOptimizer::setControlPoints(const Eigen::MatrixXd &points)
  {
    cps_.points = points;
  }

  void BsplineOptimizer::setBsplineInterval(const double &ts) { bspline_interval_ = ts; }

  void BsplineOptimizer::setSwarmTrajs(SwarmTrajData *swarm_trajs_ptr) { swarm_trajs_ = swarm_trajs_ptr; }

  void BsplineOptimizer::setDroneId(const int drone_id) { drone_id_ = drone_id; }

  void BsplineOptimizer::setNeuralObstacleSamples(const std::vector<Eigen::Vector3d> &query_points,
                                                  const std::vector<Eigen::Vector3d> &clearance_gradients,
                                                  const std::vector<double> &clearances,
                                                  const std::vector<double> &supports,
                                                  const std::vector<double> &penalties,
                                                  const std::vector<int> &control_point_indices,
                                                  double weight_scale)
  {
    neural_obstacle_samples_.clear();
    neural_obstacle_constraints_ready_ = false;
    if (!use_neural_guidance_ && !use_neural_obstacle_oracle_)
    {
      return;
    }

    size_t sample_count = query_points.size();
    sample_count = std::min(sample_count, clearance_gradients.size());
    sample_count = std::min(sample_count, clearances.size());
    sample_count = std::min(sample_count, supports.size());
    sample_count = std::min(sample_count, penalties.size());
    sample_count = std::min(sample_count, control_point_indices.size());
    neural_obstacle_samples_.reserve(sample_count);

    for (size_t i = 0; i < sample_count; ++i)
    {
      if (!query_points[i].allFinite() || !clearance_gradients[i].allFinite())
      {
        continue;
      }

      double penalty = penalties[i];
      double clearance = clearances[i];
      double support = supports[i];
      if (!std::isfinite(penalty) || !std::isfinite(clearance) || !std::isfinite(support) ||
          (!use_neural_obstacle_oracle_ && penalty <= neural_guidance_min_penalty_))
      {
        continue;
      }

      Eigen::Vector3d direction = clearance_gradients[i];
      double direction_norm = direction.norm();
      if (direction_norm <= 1.0e-6)
      {
        continue;
      }
      direction /= direction_norm;

      NeuralObstacleSample sample;
      sample.query_point = query_points[i];
      sample.direction = direction;
      sample.clearance = clearance;
      sample.support = std::clamp(support, 0.0, 1.0);
      sample.penalty = penalty;
      sample.weight_scale = std::max(0.0, weight_scale);
      sample.boundary_point = sample.query_point - sample.clearance * sample.direction;
      sample.control_point_index = control_point_indices[i];
      neural_obstacle_samples_.push_back(sample);
    }

    neural_obstacle_constraints_ready_ = !neural_obstacle_samples_.empty();
  }

  void BsplineOptimizer::setDirectNeuralLatent(const std::vector<float> &latent)
  {
    if (neural_field_runtime_)
    {
      neural_field_runtime_->setLatent(latent);
    }
  }

  void BsplineOptimizer::setDirectNeuralContext(const std::vector<float> &latent,
                                                const Eigen::Vector3d &world_position,
                                                const Eigen::Quaterniond &world_orientation)
  {
    if (!neural_field_runtime_)
    {
      return;
    }
    setDirectNeuralLatent(latent);
    if (world_position.allFinite() && world_orientation.coeffs().allFinite() &&
        world_orientation.norm() > 1.0e-6)
    {
      direct_neural_world_position_ = world_position;
      direct_neural_world_orientation_ = world_orientation.normalized();
      direct_neural_pose_ready_ = true;
    }
    else
    {
      direct_neural_pose_ready_ = false;
    }
  }

  void BsplineOptimizer::clearDirectNeuralContext()
  {
    if (neural_field_runtime_)
    {
      neural_field_runtime_->setLatent({});
    }
    direct_neural_pose_ready_ = false;
    direct_neural_world_position_.setZero();
    direct_neural_world_orientation_ = Eigen::Quaterniond::Identity();
  }

  void BsplineOptimizer::clearNeuralObstacleSamples()
  {
    neural_obstacle_samples_.clear();
    neural_obstacle_constraints_ready_ = false;
  }

  const BsplineOptimizer::NeuralObstacleSample *BsplineOptimizer::selectNeuralObstacleSample(
      const Eigen::Vector3d &ctrl_point,
      int local_control_point_index) const
  {
    if (neural_obstacle_samples_.empty())
    {
      return nullptr;
    }

    const NeuralObstacleSample *best_sample = nullptr;
    double best_dist = std::numeric_limits<double>::infinity();
    const double support_threshold = std::clamp(neural_obstacle_min_support_, 0.0, 1.0);
    const double alignment_distance =
        use_neural_obstacle_oracle_ ? std::max(indexed_guidance_max_alignment_distance_, neural_guidance_max_sample_distance_)
                                    : indexed_guidance_max_alignment_distance_;

    const NeuralObstacleSample *aligned_sample = nullptr;
    if ((use_indexed_neural_guidance_ || use_neural_obstacle_oracle_) && local_control_point_index >= 0)
    {
      for (const auto &sample : neural_obstacle_samples_)
      {
        if (sample.support < support_threshold ||
            sample.control_point_index != local_control_point_index)
        {
          continue;
        }
        if ((ctrl_point - sample.query_point).norm() > alignment_distance)
        {
          continue;
        }
        aligned_sample = &sample;
        break;
      }
    }

    for (const auto &sample : neural_obstacle_samples_)
    {
      if (sample.support < support_threshold)
      {
        continue;
      }
      double query_distance = (ctrl_point - sample.query_point).norm();
      if (query_distance > neural_guidance_max_sample_distance_)
      {
        continue;
      }
      double signed_distance = (ctrl_point - sample.boundary_point).dot(sample.direction);
      if (signed_distance < best_dist)
      {
        best_dist = signed_distance;
        best_sample = &sample;
      }
    }

    if (aligned_sample != nullptr)
    {
      if (use_neural_obstacle_oracle_)
      {
        return aligned_sample;
      }
      double aligned_dist = (ctrl_point - aligned_sample->boundary_point).dot(aligned_sample->direction);
      if (best_sample == nullptr || aligned_dist <= best_dist + indexed_guidance_max_distance_gap_)
      {
        best_sample = aligned_sample;
      }
    }

    return best_sample;
  }

  bool BsplineOptimizer::assignNeuralObstacleConstraints(
      const Eigen::MatrixXd &points,
      std::vector<std::pair<int, int>> *violating_segments)
  {
    neural_obstacle_constraints_ready_ = false;
    if (cps_.size <= 0)
    {
      return false;
    }

    for (int i = 0; i < cps_.size; ++i)
    {
      cps_.base_point[i].clear();
      cps_.direction[i].clear();
      cps_.flag_temp[i] = false;
    }

    if (neural_obstacle_samples_.empty())
    {
      return true;
    }

    if (violating_segments != nullptr)
    {
      violating_segments->clear();
    }

    const int end_idx = std::min<int>(points.cols(), cps_.size) - order_;
    bool have_any_constraint = false;
    bool segment_open = false;
    int segment_start = -1;
    for (int i = order_; i < end_idx; ++i)
    {
      const NeuralObstacleSample *sample = selectNeuralObstacleSample(points.col(i), i - order_);
      if (sample == nullptr)
      {
        if (segment_open && violating_segments != nullptr)
        {
          violating_segments->push_back(std::make_pair(segment_start, i - 1));
          segment_open = false;
        }
        continue;
      }

      cps_.base_point[i].push_back(sample->boundary_point);
      cps_.direction[i].push_back(sample->direction);
      have_any_constraint = true;

      const double signed_distance = (points.col(i) - sample->boundary_point).dot(sample->direction);
      const bool violating = signed_distance < cps_.clearance;
      cps_.flag_temp[i] = violating;
      if (violating && !segment_open)
      {
        segment_start = i;
        segment_open = true;
      }
      else if (!violating && segment_open && violating_segments != nullptr)
      {
        violating_segments->push_back(std::make_pair(segment_start, i - 1));
        segment_open = false;
      }
    }

    if (segment_open && violating_segments != nullptr)
    {
      violating_segments->push_back(std::make_pair(segment_start, end_idx - 1));
    }

    neural_obstacle_constraints_ready_ = have_any_constraint;
    return have_any_constraint;
  }

  bool BsplineOptimizer::preconditionNeuralTrajectory(Eigen::MatrixXd &points)
  {
    if (!use_neural_obstacle_oracle_ || neural_obstacle_samples_.empty())
    {
      return false;
    }

    const int last_idx = std::min<int>(points.cols(), cps_.size);
    const int end_idx = last_idx - order_;
    const int max_iterations = std::max(0, neural_oracle_precondition_iterations_);
    if (max_iterations <= 0 || end_idx <= order_)
    {
      return false;
    }

    const double target_margin = std::max(0.0, neural_oracle_precondition_margin_);
    const double max_step = std::max(1.0e-3, neural_oracle_precondition_max_step_);
    const double neighbor_spread = std::clamp(neural_oracle_neighbor_spread_, 0.0, 1.0);
    bool applied_any_shift = false;
    int total_shifted_points = 0;

    for (int iter = 0; iter < max_iterations; ++iter)
    {
      if (!assignNeuralObstacleConstraints(points, nullptr))
      {
        break;
      }

      Eigen::MatrixXd accumulated_shift = Eigen::MatrixXd::Zero(3, last_idx);
      std::vector<int> hit_count(static_cast<size_t>(last_idx), 0);
      bool have_active_violation = false;

      for (int i = order_; i < end_idx; ++i)
      {
        const NeuralObstacleSample *sample = selectNeuralObstacleSample(points.col(i), i - order_);
        if (sample == nullptr)
        {
          continue;
        }

        const double signed_distance = (points.col(i) - sample->boundary_point).dot(sample->direction);
        const double target_distance = cps_.clearance + target_margin;
        if (signed_distance >= target_distance)
        {
          continue;
        }

        have_active_violation = true;
        const double deficit = target_distance - signed_distance;
        const bool near_start = i <= order_ + 2;
        const double effective_max_step = max_step * (near_start ? 1.8 : 1.0);
        const double step = std::min(effective_max_step,
                                     std::max(0.05 * cps_.clearance, (near_start ? 1.1 : 0.85) * deficit));
        if (step <= 1.0e-6)
        {
          continue;
        }

        const Eigen::Vector3d shift = step * sample->direction;
        accumulated_shift.col(i) += shift;
        hit_count[static_cast<size_t>(i)] += 1;

        if (neighbor_spread > 1.0e-6)
        {
          if (i - 1 >= order_)
          {
            accumulated_shift.col(i - 1) += neighbor_spread * shift;
            hit_count[static_cast<size_t>(i - 1)] += 1;
          }
          if (i + 1 < end_idx)
          {
            accumulated_shift.col(i + 1) += neighbor_spread * shift;
            hit_count[static_cast<size_t>(i + 1)] += 1;
          }
        }

        // If the obstacle is directly ahead of the start, move the downstream
        // corridor together instead of only bending a single local control point.
        if (near_start)
        {
          for (int k = i + 2; k < end_idx; ++k)
          {
            const double tail_scale = std::max(0.12, 0.55 * std::exp(-0.45 * static_cast<double>(k - i - 2)));
            accumulated_shift.col(k) += tail_scale * shift;
            hit_count[static_cast<size_t>(k)] += 1;
          }
        }
      }

      if (!have_active_violation)
      {
        break;
      }

      int shifted_this_iter = 0;
      for (int i = order_; i < last_idx; ++i)
      {
        const int count = hit_count[static_cast<size_t>(i)];
        if (count <= 0)
        {
          continue;
        }
        points.col(i) += accumulated_shift.col(i) / static_cast<double>(count);
        applied_any_shift = true;
        ++shifted_this_iter;
      }
      total_shifted_points += shifted_this_iter;
    }

    if (applied_any_shift)
    {
      assignNeuralObstacleConstraints(points, nullptr);
      RCLCPP_INFO(rclcpp::get_logger("neural_oracle"),
                  "Neural preconditioning shifted %d control points across %d iterations.",
                  total_shifted_points,
                  max_iterations);
    }
    return applied_any_shift;
  }

  bool BsplineOptimizer::evaluateNeuralTrajectoryPenetration(const Eigen::MatrixXd &points,
                                                             bool *near_start_penetration,
                                                             double *violation_time,
                                                             double *violation_signed_distance,
                                                             double *violation_required_clearance,
                                                             int *violation_local_control_point_index,
                                                             int *violation_sample_control_point_index) const
  {
    if (near_start_penetration != nullptr)
    {
      *near_start_penetration = false;
    }
    if (violation_time != nullptr)
    {
      *violation_time = -1.0;
    }
    if (violation_signed_distance != nullptr)
    {
      *violation_signed_distance = std::numeric_limits<double>::quiet_NaN();
    }
    if (violation_required_clearance != nullptr)
    {
      *violation_required_clearance = std::numeric_limits<double>::quiet_NaN();
    }
    if (violation_local_control_point_index != nullptr)
    {
      *violation_local_control_point_index = -1;
    }
    if (violation_sample_control_point_index != nullptr)
    {
      *violation_sample_control_point_index = -1;
    }
    if (!use_neural_obstacle_oracle_ ||
        neural_obstacle_samples_.empty() ||
        points.cols() < order_ + 1 ||
        bspline_interval_ <= 1.0e-6)
    {
      return false;
    }

    UniformBspline traj(points, 3, bspline_interval_);
    double tm, tmp;
    traj.getTimeSpan(tm, tmp);
    const double horizon_end = tm + (tmp - tm) * 2.0 / 3.0;
    const double near_start_ramp_horizon = tm + 2.0 * bspline_interval_;
    const double near_start_limit = tm + 1.2 * bspline_interval_;
    const double sample_dt = std::max(0.02, bspline_interval_ / 4.0);
    const int max_local_control_point_index =
        std::max(0, static_cast<int>(points.cols()) - 2 * order_ - 1);
    double start_required_clearance = cps_.clearance;
    {
      const Eigen::Vector3d start_query_point = traj.evaluateDeBoorT(tm);
      const NeuralObstacleSample *start_sample = selectNeuralObstacleSample(start_query_point, 0);
      if (start_sample != nullptr)
      {
        const double start_signed_distance =
            (start_query_point - start_sample->boundary_point).dot(start_sample->direction);
        if (std::isfinite(start_signed_distance))
        {
          start_required_clearance = std::min(cps_.clearance, start_signed_distance);
        }
      }
    }

    for (double t = tm; t <= horizon_end + 1.0e-6; t += sample_dt)
    {
      const Eigen::Vector3d query_point = traj.evaluateDeBoorT(std::min(t, horizon_end));
      const double local_progress = std::max(0.0, (t - tm) / std::max(1.0e-3, bspline_interval_));
      const int local_control_point_index =
          std::clamp(static_cast<int>(std::floor(local_progress)), 0, max_local_control_point_index);
      const NeuralObstacleSample *sample = selectNeuralObstacleSample(query_point, local_control_point_index);
      if (sample == nullptr)
      {
        continue;
      }

      const double signed_distance = (query_point - sample->boundary_point).dot(sample->direction);
      double required_clearance = cps_.clearance;
      if (t < near_start_ramp_horizon)
      {
        const double ramp_alpha =
            std::clamp((t - tm) / std::max(1.0e-3, near_start_ramp_horizon - tm), 0.0, 1.0);
        required_clearance =
            start_required_clearance + ramp_alpha * (cps_.clearance - start_required_clearance);
      }

      if (signed_distance < required_clearance)
      {
        if (violation_time != nullptr)
        {
          *violation_time = t - tm;
        }
        if (violation_signed_distance != nullptr)
        {
          *violation_signed_distance = signed_distance;
        }
        if (violation_required_clearance != nullptr)
        {
          *violation_required_clearance = required_clearance;
        }
        if (violation_local_control_point_index != nullptr)
        {
          *violation_local_control_point_index = local_control_point_index;
        }
        if (violation_sample_control_point_index != nullptr)
        {
          *violation_sample_control_point_index = sample->control_point_index;
        }
        if (near_start_penetration != nullptr && t <= near_start_limit)
        {
          const double near_start_abort_threshold =
              std::min(0.0, start_required_clearance - 0.05);
          *near_start_penetration = signed_distance <= near_start_abort_threshold;
        }
        return true;
      }
    }

    return false;
  }

  // 返回多个安全的控制点集
  std::vector<ControlPoints> BsplineOptimizer::distinctiveTrajs(vector<std::pair<int, int>> segments)
  {
    if (segments.size() == 0) // will be invoked again later.
    {
      std::vector<ControlPoints> oneSeg;
      oneSeg.push_back(cps_);
      return oneSeg;
    }

    constexpr int MAX_TRAJS = 8;                                                                            // 最多的轨迹数量
    constexpr int VARIS = 2;                                                                                // 允许的变化种类数
    int seg_upbound = std::min((int)segments.size(), static_cast<int>(floor(log(MAX_TRAJS) / log(VARIS)))); // 允许变换的片段数量上限
    std::vector<ControlPoints> control_pts_buf;
    control_pts_buf.reserve(MAX_TRAJS);
    const double RESOLUTION = grid_map_->getResolution();
    const double CTRL_PT_DIST = (cps_.points.col(0) - cps_.points.col(cps_.size - 1)).norm() / (cps_.size - 1); // 计算控制点间的平均距离

    // Step 1. Find the opposite vectors and base points for every segment.
    std::vector<std::pair<ControlPoints, ControlPoints>> RichInfoSegs;
    // 初始化两套控制点信息
    for (int i = 0; i < seg_upbound; i++)
    {
      std::pair<ControlPoints, ControlPoints> RichInfoOneSeg;
      ControlPoints RichInfoOneSeg_temp;
      // 获取指定片段的控制点信息
      cps_.segment(RichInfoOneSeg_temp, segments[i].first, segments[i].second);
      RichInfoOneSeg.first = RichInfoOneSeg_temp;
      RichInfoOneSeg.second = RichInfoOneSeg_temp;
      RichInfoSegs.push_back(RichInfoOneSeg);

      // cout << "RichInfoOneSeg_temp, out" << endl;
      // cout << "RichInfoSegs[" << i << "].first" << endl;
      // for ( int k=0; k<RichInfoOneSeg_temp.size; k++ )
      //   if ( RichInfoOneSeg_temp.base_point[k].size() > 0 )
      //   {
      //     cout << "###" << RichInfoOneSeg_temp.points.col(k).transpose() << endl;
      //     for (int k2 = 0; k2 < RichInfoOneSeg_temp.base_point[k].size(); k2++)
      //     {
      //       cout << "      " << RichInfoOneSeg_temp.base_point[k][k2].transpose() << " @ " << RichInfoOneSeg_temp.direction[k][k2].transpose() << endl;
      //     }
      //   }
    }

    for (int i = 0; i < seg_upbound; i++)
    {

      // 1.1 Find the start occupied point id and the last occupied point id
      if (RichInfoSegs[i].first.size > 1)
      {
        int occ_start_id = -1, occ_end_id = -1;
        Eigen::Vector3d occ_start_pt, occ_end_pt;
        for (int j = 0; j < RichInfoSegs[i].first.size - 1; j++)
        {
          // cout << "A *" << j << "*" << endl;
          //  遍历每个控制点及其后一个点，在两点间通过线性插值生成采样点
          double step_size = RESOLUTION / (RichInfoSegs[i].first.points.col(j) - RichInfoSegs[i].first.points.col(j + 1)).norm() / 2;
          for (double a = 1; a > 0; a -= step_size)
          {
            Eigen::Vector3d pt(a * RichInfoSegs[i].first.points.col(j) + (1 - a) * RichInfoSegs[i].first.points.col(j + 1));
            // cout << " " << grid_map_->getInflateOccupancy(pt) << " pt=" << pt.transpose() << endl;
            //  如果检测到在障碍物内，则存储对应数据
            if (grid_map_->getInflateOccupancy(pt))
            {
              occ_start_id = j;
              occ_start_pt = pt;
              goto exit_multi_loop1;
            }
          }
        }
      exit_multi_loop1:;
        // 查找片段与最后一个障碍物的交点
        for (int j = RichInfoSegs[i].first.size - 1; j >= 1; j--)
        {
          // cout << "j=" << j << endl;
          // cout << "B *" << j << "*" << endl;
          ;
          // 和上面同样的采样，然后检测是否在障碍物中
          double step_size = RESOLUTION / (RichInfoSegs[i].first.points.col(j) - RichInfoSegs[i].first.points.col(j - 1)).norm();
          for (double a = 1; a > 0; a -= step_size)
          {
            Eigen::Vector3d pt(a * RichInfoSegs[i].first.points.col(j) + (1 - a) * RichInfoSegs[i].first.points.col(j - 1));
            // cout << " " << grid_map_->getInflateOccupancy(pt) << " pt=" << pt.transpose() << endl;
            ;
            if (grid_map_->getInflateOccupancy(pt))
            {
              occ_end_id = j;
              occ_end_pt = pt;
              goto exit_multi_loop2;
            }
          }
        }
      exit_multi_loop2:;

        // double check
        // 如果片段的起点或者终点在障碍物中，将会被移除
        if (occ_start_id == -1 || occ_end_id == -1)
        {
          // It means that the first or the last control points of one segment are in obstacles, which is not allowed.
          // ROS_WARN("What? occ_start_id=%d, occ_end_id=%d", occ_start_id, occ_end_id);

          segments.erase(segments.begin() + i);
          RichInfoSegs.erase(RichInfoSegs.begin() + i);
          seg_upbound--;
          i--;

          continue;

          // cout << "RichInfoSegs[" << i << "].first" << endl;
          // for (int k = 0; k < RichInfoSegs[i].first.size; k++)
          // {
          //   if (RichInfoSegs[i].first.base_point.size() > 0)
          //   {
          //     cout << "###" << RichInfoSegs[i].first.points.col(k).transpose() << endl;
          //     for (int k2 = 0; k2 < RichInfoSegs[i].first.base_point[k].size(); k2++)
          //     {
          //       cout << "      " << RichInfoSegs[i].first.base_point[k][k2].transpose() << " @ " << RichInfoSegs[i].first.direction[k][k2].transpose() << endl;
          //     }
          //   }
          // }
        }

        // 1.2 Reverse the vector and find new base points from occ_start_id to occ_end_id.
        for (int j = occ_start_id; j <= occ_end_id; j++)
        {
          Eigen::Vector3d base_pt_reverse, base_vec_reverse;
          // 检查控制点的base point是否为1
          if (RichInfoSegs[i].first.base_point[j].size() != 1)
          {
            cout << "RichInfoSegs[" << i << "].first.base_point[" << j << "].size()=" << RichInfoSegs[i].first.base_point[j].size() << endl;
            RCLCPP_ERROR(rclcpp::get_logger("distinctiveTrajs"), "Wrong number of base_points!!! Should not be happen!.");

            cout << setprecision(5);
            cout << "cps_" << endl;
            cout << " clearance=" << cps_.clearance << " cps.size=" << cps_.size << endl;
            // 输出错误信息
            for (int temp_i = 0; temp_i < cps_.size; temp_i++)
            {
              if (cps_.base_point[temp_i].size() > 1 && cps_.base_point[temp_i].size() < 1000)
              {
                RCLCPP_ERROR(rclcpp::get_logger("distinctiveTrajs"), "Should not happen!!!");
                cout << "######" << cps_.points.col(temp_i).transpose() << endl;
                for (size_t temp_j = 0; temp_j < cps_.base_point[temp_i].size(); temp_j++)
                  cout << "      " << cps_.base_point[temp_i][temp_j].transpose() << " @ " << cps_.direction[temp_i][temp_j].transpose() << endl;
              }
            }

            std::vector<ControlPoints> blank;
            return blank;
          }

          // 通过取反获得相反方向的向量
          base_vec_reverse = -RichInfoSegs[i].first.direction[j][0];

          // The start and the end case must get taken special care of.
          // 若当前控制点为片段的起始点 occ_start_id，则将障碍物交点 occ_start_pt 直接设为 base_pt_reverse
          if (j == occ_start_id)
          {
            base_pt_reverse = occ_start_pt;
          }
          // 若当前控制点为片段的终止点 occ_end_id，则将终点交点 occ_end_pt 设为 base_pt_reverse
          else if (j == occ_end_id)
          {
            base_pt_reverse = occ_end_pt;
          }
          // 对于片段中的中间控制点，将基准点 base_pt_reverse 设置为当前控制点 points.col(j) 沿反向向量 base_vec_reverse 方向延伸的某一距离位置
          else
          {
            base_pt_reverse = RichInfoSegs[i].first.points.col(j) + base_vec_reverse * (RichInfoSegs[i].first.base_point[j][0] - RichInfoSegs[i].first.points.col(j)).norm();
          }

          // 检查base_pt_reverse是否在障碍物中
          if (grid_map_->getInflateOccupancy(base_pt_reverse)) // Search outward.
          {
            // 最大搜索范围
            double l_upbound = 5 * CTRL_PT_DIST; // "5" is the threshold.
            double l = RESOLUTION;
            for (; l <= l_upbound; l += RESOLUTION)
            {
              // 不断将控制点向外移动，寻找不在障碍物中的控制点
              Eigen::Vector3d base_pt_temp = base_pt_reverse + l * base_vec_reverse;
              // cout << base_pt_temp.transpose() << endl;
              if (!grid_map_->getInflateOccupancy(base_pt_temp))
              {
                RichInfoSegs[i].second.base_point[j][0] = base_pt_temp;
                RichInfoSegs[i].second.direction[j][0] = base_vec_reverse;
                break;
              }
            }
            // 如果找不到则删除这一段
            if (l > l_upbound)
            {
              RCLCPP_WARN(rclcpp::get_logger("distinctiveTrajs"), "Can't find the new base points at the opposite within the threshold. i=%d, j=%d", i, j);

              segments.erase(segments.begin() + i);
              RichInfoSegs.erase(RichInfoSegs.begin() + i);
              seg_upbound--;
              i--;

              goto exit_multi_loop3; // break "for (int j = 0; j < RichInfoSegs[i].first.size; j++)"
            }
          }
          // 如果距离控制点足够远且不再障碍物中则无需继续搜索
          else if ((base_pt_reverse - RichInfoSegs[i].first.points.col(j)).norm() >= RESOLUTION) // Unnecessary to search.
          {
            RichInfoSegs[i].second.base_point[j][0] = base_pt_reverse;
            RichInfoSegs[i].second.direction[j][0] = base_vec_reverse;
          }
          // 基点和控制点太近则删除这一段
          else
          {
            RCLCPP_WARN(rclcpp::get_logger("distinctiveTrajs"), "base_point and control point are too close!");
            cout << "base_point=" << RichInfoSegs[i].first.base_point[j][0].transpose() << " control point=" << RichInfoSegs[i].first.points.col(j).transpose() << endl;

            segments.erase(segments.begin() + i);
            RichInfoSegs.erase(RichInfoSegs.begin() + i);
            seg_upbound--;
            i--;

            goto exit_multi_loop3; // break "for (int j = 0; j < RichInfoSegs[i].first.size; j++)"
          }
        }

        // 1.3 Assign the base points to control points within [0, occ_start_id) and (occ_end_id, RichInfoSegs[i].first.size()-1].
        if (RichInfoSegs[i].second.size)
        {
          // 为片段起点之前和终点之后的控制点设置统一的基准点和方向，使得这些控制点在障碍物影响范围外时能够保持一致的路径属性
          for (int j = occ_start_id - 1; j >= 0; j--)
          {
            RichInfoSegs[i].second.base_point[j][0] = RichInfoSegs[i].second.base_point[occ_start_id][0];
            RichInfoSegs[i].second.direction[j][0] = RichInfoSegs[i].second.direction[occ_start_id][0];
          }
          for (int j = occ_end_id + 1; j < RichInfoSegs[i].second.size; j++)
          {
            RichInfoSegs[i].second.base_point[j][0] = RichInfoSegs[i].second.base_point[occ_end_id][0];
            RichInfoSegs[i].second.direction[j][0] = RichInfoSegs[i].second.direction[occ_end_id][0];
          }
        }

      exit_multi_loop3:;
      }
      // 片段只有一个控制点的情况
      else if (RichInfoSegs[i].first.size == 1)
      {
        cout << "i=" << i << " RichInfoSegs.size()=" << RichInfoSegs.size() << endl;
        cout << "RichInfoSegs[i].first.size=" << RichInfoSegs[i].first.size << endl;
        cout << "RichInfoSegs[i].first.direction.size()=" << RichInfoSegs[i].first.direction.size() << endl;
        cout << "RichInfoSegs[i].first.direction[0].size()=" << RichInfoSegs[i].first.direction[0].size() << endl;
        cout << "RichInfoSegs[i].first.points.cols()=" << RichInfoSegs[i].first.points.cols() << endl;
        cout << "RichInfoSegs[i].first.base_point.size()=" << RichInfoSegs[i].first.base_point.size() << endl;
        cout << "RichInfoSegs[i].first.base_point[0].size()=" << RichInfoSegs[i].first.base_point[0].size() << endl;
        Eigen::Vector3d base_vec_reverse = -RichInfoSegs[i].first.direction[0][0];
        Eigen::Vector3d base_pt_reverse = RichInfoSegs[i].first.points.col(0) + base_vec_reverse * (RichInfoSegs[i].first.base_point[0][0] - RichInfoSegs[i].first.points.col(0)).norm();

        if (grid_map_->getInflateOccupancy(base_pt_reverse)) // Search outward.
        {
          double l_upbound = 5 * CTRL_PT_DIST; // "5" is the threshold.
          double l = RESOLUTION;
          for (; l <= l_upbound; l += RESOLUTION)
          {
            Eigen::Vector3d base_pt_temp = base_pt_reverse + l * base_vec_reverse;
            // cout << base_pt_temp.transpose() << endl;
            if (!grid_map_->getInflateOccupancy(base_pt_temp))
            {
              RichInfoSegs[i].second.base_point[0][0] = base_pt_temp;
              RichInfoSegs[i].second.direction[0][0] = base_vec_reverse;
              break;
            }
          }
          if (l > l_upbound)
          {
            RCLCPP_WARN(rclcpp::get_logger("distinctiveTrajs"), 
                        "Can't find the new base points at the opposite within the threshold, 2. i=%d", i);

            segments.erase(segments.begin() + i);
            RichInfoSegs.erase(RichInfoSegs.begin() + i);
            seg_upbound--;
            i--;
          }
        }
        else if ((base_pt_reverse - RichInfoSegs[i].first.points.col(0)).norm() >= RESOLUTION) // Unnecessary to search.
        {
          RichInfoSegs[i].second.base_point[0][0] = base_pt_reverse;
          RichInfoSegs[i].second.direction[0][0] = base_vec_reverse;
        }
        else
        {
          RCLCPP_WARN(rclcpp::get_logger("distinctiveTrajs"), 
                        "base_point and control point are too close!, 2");
          cout << "base_point=" << RichInfoSegs[i].first.base_point[0][0].transpose() << " control point=" << RichInfoSegs[i].first.points.col(0).transpose() << endl;

          segments.erase(segments.begin() + i);
          RichInfoSegs.erase(RichInfoSegs.begin() + i);
          seg_upbound--;
          i--;
        }
      }
      else
      {
        segments.erase(segments.begin() + i);
        RichInfoSegs.erase(RichInfoSegs.begin() + i);
        seg_upbound--;
        i--;
      }
    }
    // cout << "A3" << endl;

    // Step 2. Assemble each segment to make up the new control point sequence.
    // 将每个分段组合起来，组成新的控制点序列
    if (seg_upbound == 0) // After the erase operation above, segment legth will decrease to 0 again.
    {
      std::vector<ControlPoints> oneSeg;
      oneSeg.push_back(cps_);
      return oneSeg;
    }

    // 初始化选择向量
    std::vector<int> selection(seg_upbound);
    std::fill(selection.begin(), selection.end(), 0);
    selection[0] = -1; // init
    // 计算最大组合数
    int max_traj_nums = static_cast<int>(pow(VARIS, seg_upbound));
    for (int i = 0; i < max_traj_nums; i++)
    {
      // 2.1 Calculate the selection table.
      int digit_id = 0;
      selection[digit_id]++;
      // 生成一个选择表
      while (digit_id < seg_upbound && selection[digit_id] >= VARIS)
      {
        selection[digit_id] = 0;
        digit_id++;
        if (digit_id >= seg_upbound)
        {
          RCLCPP_ERROR(rclcpp::get_logger("distinctiveTrajs"), 
                        "Should not happen!!! digit_id=%d, seg_upbound=%d", digit_id, seg_upbound);
          
        }
        selection[digit_id]++;
      }

      // 2.2 Assign params according to the selection table.
      ControlPoints cpsOneSample;
      cpsOneSample.resize(cps_.size);
      cpsOneSample.clearance = cps_.clearance;
      int cp_id = 0, seg_id = 0, cp_of_seg_id = 0;
      // 遍历所有控制点
      while (/*seg_id < RichInfoSegs.size() ||*/ cp_id < cps_.size)
      {
        // cout << "A ";
        //  if ( seg_id >= RichInfoSegs.size() )
        //  {
        //    cout << "seg_id=" << seg_id << " RichInfoSegs.size()=" << RichInfoSegs.size() << endl;
        //  }
        //  if ( cp_id >= cps_.base_point.size() )
        //  {
        //    cout << "cp_id=" << cp_id << " cps_.base_point.size()=" << cps_.base_point.size() << endl;
        //  }
        //  if ( cp_of_seg_id >= RichInfoSegs[seg_id].first.base_point.size() )
        //  {
        //    cout << "cp_of_seg_id=" << cp_of_seg_id << " RichInfoSegs[seg_id].first.base_point.size()=" << RichInfoSegs[seg_id].first.base_point.size() << endl;
        //  }
        //  判断控制点是否在当前控制范围内
        //  如果不在则直接从原始控制点集中复制数据
        if (seg_id >= seg_upbound || cp_id < segments[seg_id].first || cp_id > segments[seg_id].second)
        {
          cpsOneSample.points.col(cp_id) = cps_.points.col(cp_id);
          cpsOneSample.base_point[cp_id] = cps_.base_point[cp_id];
          cpsOneSample.direction[cp_id] = cps_.direction[cp_id];
        }
        // 如果 cp_id 位于当前片段范围内，根据 selection[seg_id] 的值选择片段的第一套或第二套基准点和方向
        else if (cp_id >= segments[seg_id].first && cp_id <= segments[seg_id].second)
        {
          if (!selection[seg_id]) // zx-todo
          {
            cpsOneSample.points.col(cp_id) = RichInfoSegs[seg_id].first.points.col(cp_of_seg_id);
            cpsOneSample.base_point[cp_id] = RichInfoSegs[seg_id].first.base_point[cp_of_seg_id];
            cpsOneSample.direction[cp_id] = RichInfoSegs[seg_id].first.direction[cp_of_seg_id];
            cp_of_seg_id++;
          }
          else
          {
            if (RichInfoSegs[seg_id].second.size)
            {
              cpsOneSample.points.col(cp_id) = RichInfoSegs[seg_id].second.points.col(cp_of_seg_id);
              cpsOneSample.base_point[cp_id] = RichInfoSegs[seg_id].second.base_point[cp_of_seg_id];
              cpsOneSample.direction[cp_id] = RichInfoSegs[seg_id].second.direction[cp_of_seg_id];
              cp_of_seg_id++;
            }
            else
            {
              // Abandon this trajectory.
              goto abandon_this_trajectory;
            }
          }

          // 当遍历到片段的最后一个控制点时，将 cp_of_seg_id 重置为 0，并将 seg_id 指向下一个片段
          if (cp_id == segments[seg_id].second)
          {
            cp_of_seg_id = 0;
            seg_id++;
          }
        }
        else
        {
          RCLCPP_ERROR(rclcpp::get_logger("distinctiveTrajs"), 
                    "Shold not happen!!!!, cp_id=%d, seg_id=%d, segments.front().first=%d, segments.back().second=%d, segments[seg_id].first=%d, segments[seg_id].second=%d",
                    cp_id, seg_id, segments.front().first, segments.back().second, segments[seg_id].first, segments[seg_id].second);
        }

        cp_id++;
      }

      control_pts_buf.push_back(cpsOneSample);

    abandon_this_trajectory:;
    }

    return control_pts_buf;
  } // namespace ego_planner

  /* This function is very similar to check_collision_and_rebound().
   * It was written separately, just because I did it once and it has been running stably since March 2020.
   * But I will merge then someday.*/
  // 初始化控制点
  std::vector<std::pair<int, int>> BsplineOptimizer::initControlPoints(Eigen::MatrixXd &init_points, bool flag_first_init /*= true*/)
  {
    const double active_clearance = use_neural_obstacle_oracle_ ? neural_obstacle_clearance_ : dist0_;

    if (flag_first_init)
    {
      cps_.clearance = active_clearance;
      cps_.resize(init_points.cols());
      cps_.points = init_points;
    }
    else
    {
      cps_.clearance = active_clearance;
    }

    if (use_neural_obstacle_oracle_)
    {
      std::vector<std::pair<int, int>> blank_ret;
      RCLCPP_INFO(rclcpp::get_logger("initControlPoints"),
                  "Neural-primary initControlPoints start. cols=%ld first_init=%d samples=%zu clearance=%.3f",
                  static_cast<long>(init_points.cols()),
                  flag_first_init,
                  neural_obstacle_samples_.size(),
                  cps_.clearance);
      if (!assignNeuralObstacleConstraints(init_points, nullptr))
      {
        RCLCPP_WARN(rclcpp::get_logger("initControlPoints"),
                    "Neural-primary initControlPoints has no valid neural obstacle constraints.");
      }
      else if (preconditionNeuralTrajectory(init_points))
      {
        cps_.points = init_points;
      }
      RCLCPP_INFO(rclcpp::get_logger("initControlPoints"),
                  "Neural-primary initControlPoints ready. constraints=%d",
                  neural_obstacle_constraints_ready_);
      return blank_ret;
    }

    /*** Segment the initial trajectory according to obstacles ***/
    // 进入或离开障碍物稳定的时间间隔
    constexpr int ENOUGH_INTERVAL = 2;
    // 障碍物检测的步长
    double step_size = grid_map_->getResolution() / ((init_points.col(0) - init_points.rightCols(1)).norm() / (init_points.cols() - 1)) / 1.5;
    int in_id = -1, out_id = -1;
    vector<std::pair<int, int>> segment_ids;
    int same_occ_state_times = ENOUGH_INTERVAL + 1;
    bool occ, last_occ = false;
    // 标识片段的起点和终点是否找到
    bool flag_got_start = false, flag_got_end = false, flag_got_end_maybe = false;
    int i_end = (int)init_points.cols() - order_ - ((int)init_points.cols() - 2 * order_) / 3; // only check closed 2/3 points.
    // 遍历所有点
    for (int i = order_; i <= i_end; ++i)
    {
      // cout << " *" << i-1 << "*" ;
      //  相邻两个点之间进行线性插值并检测障碍物
      for (double a = 1.0; a > 0.0; a -= step_size)
      {
        // TODO:没搞懂这是干嘛的
        occ = grid_map_->getInflateOccupancy(a * init_points.col(i - 1) + (1 - a) * init_points.col(i));
        // cout << " " << occ;
        //  cout << setprecision(5);
        //  cout << (a * init_points.col(i-1) + (1-a) * init_points.col(i)).transpose() << " occ1=" << occ << endl;

        // 进入障碍物
        if (occ && !last_occ)
        {
          if (same_occ_state_times > ENOUGH_INTERVAL || i == order_)
          {
            in_id = i - 1;
            flag_got_start = true;
          }
          same_occ_state_times = 0;
          flag_got_end_maybe = false; // terminate in advance
        }
        // 离开障碍物
        else if (!occ && last_occ)
        {
          out_id = i;
          flag_got_end_maybe = true;
          same_occ_state_times = 0;
        }
        // 如果状态没发生变化
        else
        {
          ++same_occ_state_times;
        }

        // 如果已经离开障碍物，则结束
        if (flag_got_end_maybe && (same_occ_state_times > ENOUGH_INTERVAL || (i == (int)init_points.cols() - order_)))
        {
          flag_got_end_maybe = false;
          flag_got_end = true;
        }

        last_occ = occ;

        // 重置标志位并存储信息
        if (flag_got_start && flag_got_end)
        {
          flag_got_start = false;
          flag_got_end = false;
          segment_ids.push_back(std::pair<int, int>(in_id, out_id));
        }
      }
    }
    // cout << endl;

    // for (size_t i = 0; i < segment_ids.size(); i++)
    // {
    //   cout << "segment_ids=" << segment_ids[i].first << " ~ " << segment_ids[i].second << endl;
    // }

    // return in advance
    if (segment_ids.size() == 0)
    {
      vector<std::pair<int, int>> blank_ret;
      return blank_ret;
    }

    /*** a star search ***/
    // 在每个无障碍片段 segment_ids 的起点和终点之间寻找一条路径
    vector<vector<Eigen::Vector3d>> a_star_pathes;
    for (size_t i = 0; i < segment_ids.size(); ++i)
    {
      // cout << "in=" << in.transpose() << " out=" << out.transpose() << endl;
      Eigen::Vector3d in(init_points.col(segment_ids[i].first)), out(init_points.col(segment_ids[i].second));
      if (a_star_->AstarSearch(/*(in-out).norm()/10+0.05*/ 0.1, in, out))
      {
        a_star_pathes.push_back(a_star_->getPath());
      }
      else
      {
        RCLCPP_ERROR(rclcpp::get_logger("initControlPoints"), "a star error, force return!");
        vector<std::pair<int, int>> blank_ret;
        return blank_ret;
      }
    }

    /*** calculate bounds ***/
    int id_low_bound, id_up_bound;
    vector<std::pair<int, int>> bounds(segment_ids.size());
    // 遍历每一段，设置边界
    for (size_t i = 0; i < segment_ids.size(); i++)
    {

      if (i == 0) // first segment
      {
        id_low_bound = order_;
        if (segment_ids.size() > 1)
        {
          // 取当前片段结束点 segment_ids[0].second 和下一个片段起始点 segment_ids[1].first 的中间位置，向下取整后作为高边界
          id_up_bound = (int)(((segment_ids[0].second + segment_ids[1].first) - 1.0f) / 2); // id_up_bound : -1.0f fix()
        }
        else
        {
          // 距末尾 order_ + 1 个点的位置
          id_up_bound = init_points.cols() - order_ - 1;
        }
      }
      // 末尾的边界
      else if (i == segment_ids.size() - 1) // last segment, i != 0 here
      {
        // 尾段的低边界为当前片段起点和上一个片段终点的中间位置，向上取整
        id_low_bound = (int)(((segment_ids[i].first + segment_ids[i - 1].second) + 1.0f) / 2); // id_low_bound : +1.0f ceil()
        // 距末尾点 order_ + 1 个点
        id_up_bound = init_points.cols() - order_ - 1;
      }
      else
      {
        // 低边界：为当前片段起点和前一片段终点的中间位置，向上取整
        id_low_bound = (int)(((segment_ids[i].first + segment_ids[i - 1].second) + 1.0f) / 2); // id_low_bound : +1.0f ceil()
        // 高边界：为当前片段终点和下一片段起点的中间位置，向下取整
        id_up_bound = (int)(((segment_ids[i].second + segment_ids[i + 1].first) - 1.0f) / 2); // id_up_bound : -1.0f fix()
      }

      bounds[i] = std::pair<int, int>(id_low_bound, id_up_bound);
    }

    // cout << "+++++++++" << endl;
    // for ( int j=0; j<bounds.size(); ++j )
    // {
    //   cout << bounds[j].first << "  " << bounds[j].second << endl;
    // }

    /*** Adjust segment length ***/
    vector<std::pair<int, int>> adjusted_segment_ids(segment_ids.size());
    // 控制点的最小比例
    constexpr double MINIMUM_PERCENT = 0.0; // Each segment is guaranteed to have sufficient points to generate sufficient force
    // 控制点的最小数量
    int minimum_points = round(init_points.cols() * MINIMUM_PERCENT), num_points;
    for (size_t i = 0; i < segment_ids.size(); i++)
    {
      /*** Adjust segment length ***/
      // 获取当前片段的点数
      num_points = segment_ids[i].second - segment_ids[i].first + 1;
      // cout << "i = " << i << " first = " << segment_ids[i].first << " second = " << segment_ids[i].second << endl;
      if (num_points < minimum_points)
      {
        // 如果点数不够则在两侧扩展点，确保不能超过边界
        double add_points_each_side = (int)(((minimum_points - num_points) + 1.0f) / 2);

        adjusted_segment_ids[i].first = segment_ids[i].first - add_points_each_side >= bounds[i].first ? segment_ids[i].first - add_points_each_side : bounds[i].first;

        adjusted_segment_ids[i].second = segment_ids[i].second + add_points_each_side <= bounds[i].second ? segment_ids[i].second + add_points_each_side : bounds[i].second;
      }
      else
      {
        adjusted_segment_ids[i].first = segment_ids[i].first;
        adjusted_segment_ids[i].second = segment_ids[i].second;
      }

      // cout << "final:" << "i = " << i << " first = " << adjusted_segment_ids[i].first << " second = " << adjusted_segment_ids[i].second << endl;
    }
    // 避免重叠
    for (size_t i = 1; i < adjusted_segment_ids.size(); i++) // Avoid overlap
    {
      if (adjusted_segment_ids[i - 1].second >= adjusted_segment_ids[i].first)
      {
        double middle = (double)(adjusted_segment_ids[i - 1].second + adjusted_segment_ids[i].first) / 2.0;
        adjusted_segment_ids[i - 1].second = static_cast<int>(middle - 0.1);
        adjusted_segment_ids[i].first = static_cast<int>(middle + 1.1);
      }
    }

    // Used for return
    vector<std::pair<int, int>> final_segment_ids;

    /*** Assign data to each segment ***/
    for (size_t i = 0; i < segment_ids.size(); i++)
    {
      // step 1
      // 遍历该段所有控制点的id，并将标志位置为false
      for (int j = adjusted_segment_ids[i].first; j <= adjusted_segment_ids[i].second; ++j)
        cps_.flag_temp[j] = false;

      // step 2
      // 初始化交点标记
      int got_intersection_id = -1;
      for (int j = segment_ids[i].first + 1; j < segment_ids[i].second; ++j)
      {
        // 计算控制点的方向向量
        Eigen::Vector3d ctrl_pts_law(init_points.col(j + 1) - init_points.col(j - 1)), intersection_point;
        // A*路径的中点
        int Astar_id = a_star_pathes[i].size() / 2, last_Astar_id; // Let "Astar_id = id_of_the_most_far_away_Astar_point" will be better, but it needs more computation
        // 路径点和控制点之间的点积，判断当前路径点在控制点方向 ctrl_pts_law 的哪一侧
        double val = (a_star_pathes[i][Astar_id] - init_points.col(j)).dot(ctrl_pts_law), last_val = val;
        while (Astar_id >= 0 && Astar_id < (int)a_star_pathes[i].size())
        {
          last_Astar_id = Astar_id;

          // 根据 val 的正负决定 Astar_id 的移动方向
          if (val >= 0)
            --Astar_id;
          else
            ++Astar_id;

          val = (a_star_pathes[i][Astar_id] - init_points.col(j)).dot(ctrl_pts_law);

          if (val * last_val <= 0 && (abs(val) > 0 || abs(last_val) > 0)) // val = last_val = 0.0 is not allowed
          {
            // 寻找可能的交点，TODO:还没搞懂
            intersection_point =
                a_star_pathes[i][Astar_id] +
                ((a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id]) *
                 (ctrl_pts_law.dot(init_points.col(j) - a_star_pathes[i][Astar_id]) / ctrl_pts_law.dot(a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id])) // = t
                );

            // cout << "i=" << i << " j=" << j << " Astar_id=" << Astar_id << " last_Astar_id=" << last_Astar_id << " intersection_point = " << intersection_point.transpose() << endl;

            got_intersection_id = j;
            break;
          }
        }

        if (got_intersection_id >= 0)
        {
          // 计算交点到控制点之间的距离
          double length = (intersection_point - init_points.col(j)).norm();
          if (length > 1e-5)
          {
            cps_.flag_temp[j] = true;
            // 逐步进行采样
            for (double a = length; a >= 0.0; a -= grid_map_->getResolution())
            {
              // 通过线性插值计算采样点位置
              occ = grid_map_->getInflateOccupancy((a / length) * intersection_point + (1 - a / length) * init_points.col(j));

              if (occ || a < grid_map_->getResolution())
              {
                if (occ)
                  a += grid_map_->getResolution();
                // 记录基点并计算到控制点的方向
                cps_.base_point[j].push_back((a / length) * intersection_point + (1 - a / length) * init_points.col(j));
                cps_.direction[j].push_back((intersection_point - init_points.col(j)).normalized());
                // cout << "A " << j << endl;
                break;
              }
            }
          }
          else
          {
            got_intersection_id = -1;
          }
        }
      }

      /* Corner case: the segment length is too short. Here the control points may outside the A* path, leading to opposite gradient direction. So I have to take special care of it */
      // 当轨迹片段只有两个控制点（即长度过短）时，A* 路径的方向可能与控制点的方向不一致，导致梯度方向相反
      if (segment_ids[i].second - segment_ids[i].first == 1)
      {
        // 计算控制点方向向量和中点
        Eigen::Vector3d ctrl_pts_law(init_points.col(segment_ids[i].second) - init_points.col(segment_ids[i].first)), intersection_point;
        Eigen::Vector3d middle_point = (init_points.col(segment_ids[i].second) + init_points.col(segment_ids[i].first)) / 2;
        // 计算A*中点并判断方向，同上
        int Astar_id = a_star_pathes[i].size() / 2, last_Astar_id; // Let "Astar_id = id_of_the_most_far_away_Astar_point" will be better, but it needs more computation
        double val = (a_star_pathes[i][Astar_id] - middle_point).dot(ctrl_pts_law), last_val = val;
        while (Astar_id >= 0 && Astar_id < (int)a_star_pathes[i].size())
        {
          last_Astar_id = Astar_id;

          if (val >= 0)
            --Astar_id;
          else
            ++Astar_id;

          // 和上面不一样，这里减去的是中点
          val = (a_star_pathes[i][Astar_id] - middle_point).dot(ctrl_pts_law);

          if (val * last_val <= 0 && (abs(val) > 0 || abs(last_val) > 0)) // val = last_val = 0.0 is not allowed
          {
            // 计算交点
            intersection_point =
                a_star_pathes[i][Astar_id] +
                ((a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id]) *
                 (ctrl_pts_law.dot(middle_point - a_star_pathes[i][Astar_id]) / ctrl_pts_law.dot(a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id])) // = t
                );

            // 满足距离要求则存储相关信息
            if ((intersection_point - middle_point).norm() > 0.01) // 1cm.
            {
              cps_.flag_temp[segment_ids[i].first] = true;
              cps_.base_point[segment_ids[i].first].push_back(init_points.col(segment_ids[i].first));
              cps_.direction[segment_ids[i].first].push_back((intersection_point - middle_point).normalized());

              got_intersection_id = segment_ids[i].first;
            }
            break;
          }
        }
      }

      // step 3
      if (got_intersection_id >= 0)
      {
        // 遍历交点之后的控制点
        for (int j = got_intersection_id + 1; j <= adjusted_segment_ids[i].second; ++j)
          // 如果没被标记则将前一个控制点的信息给该点
          if (!cps_.flag_temp[j])
          {
            cps_.base_point[j].push_back(cps_.base_point[j - 1].back());
            cps_.direction[j].push_back(cps_.direction[j - 1].back());
            // cout << "AAA " << j << endl;
          }

        // 遍历交点前的控制点，如果没被标记用后一个控制点的数据赋值
        for (int j = got_intersection_id - 1; j >= adjusted_segment_ids[i].first; --j)
          if (!cps_.flag_temp[j])
          {
            cps_.base_point[j].push_back(cps_.base_point[j + 1].back());
            cps_.direction[j].push_back(cps_.direction[j + 1].back());
            // cout << "AAAA " << j << endl;
          }

        final_segment_ids.push_back(adjusted_segment_ids[i]);
      }
      else
      {
        // Just ignore, it does not matter ^_^.
        // ROS_ERROR("Failed to generate direction! segment_id=%d", i);
      }
    }

    return final_segment_ids;
  }

  // 急停情况下提前退出
  int BsplineOptimizer::earlyExit(void *func_data, const double *x, const double *g, const double fx, const double xnorm, const double gnorm, const double step, int n, int k, int ls)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);
    // cout << "k=" << k << endl;
    // cout << "opt->flag_continue_to_optimize_=" << opt->flag_continue_to_optimize_ << endl;
    return (opt->force_stop_type_ == STOP_FOR_ERROR || opt->force_stop_type_ == STOP_FOR_REBOUND);
  }

  double BsplineOptimizer::reboundStepBound(void *func_data, const double *xp, const double *d, const int n)
  {
    (void)xp;
    static rclcpp::Clock throttle_clock(RCL_STEADY_TIME);
    auto *opt = reinterpret_cast<BsplineOptimizer *>(func_data);
    if (opt == nullptr || !opt->use_direct_neural_obstacle_term_)
    {
      return std::numeric_limits<double>::infinity();
    }

    const double base_ctrl_point_step = std::max(0.0, opt->direct_neural_lbfgs_step_bound_);
    if (base_ctrl_point_step <= 1.0e-6)
    {
      return std::numeric_limits<double>::infinity();
    }
    if (!opt->direct_neural_last_eval_active_ || opt->direct_neural_last_active_sample_count_ <= 0)
    {
      return std::numeric_limits<double>::infinity();
    }

    double max_direction_norm = 0.0;
    for (int i = 0; i + 2 < n; i += 3)
    {
      const Eigen::Vector3d direction(d[i], d[i + 1], d[i + 2]);
      max_direction_norm = std::max(max_direction_norm, direction.norm());
    }

    if (max_direction_norm <= 1.0e-9)
    {
      return std::numeric_limits<double>::infinity();
    }

    double adaptive_scale = 1.0;
    const bool high_risk_cluster =
        opt->direct_neural_last_active_sample_count_ >= 6 ||
        opt->direct_neural_last_raw_traj_weight_sum_ >= 4.0 ||
        opt->direct_neural_last_min_distance_ <= 0.35;
    const bool low_confidence = opt->direct_neural_last_mean_support_ <= 0.20;
    if (high_risk_cluster && low_confidence)
    {
      const double support_ref = std::max(1.0e-3, opt->direct_neural_support_target_);
      const double distance_ref = std::max(1.0e-3, opt->direct_neural_distance_gate_);
      const double support_risk =
          std::clamp((support_ref - opt->direct_neural_last_mean_support_) / support_ref, 0.0, 1.0);
      const double distance_risk =
          std::clamp((distance_ref - opt->direct_neural_last_min_distance_) / distance_ref, 0.0, 1.0);
      const double sample_risk =
          std::clamp((static_cast<double>(opt->direct_neural_last_active_sample_count_) - 6.0) / 4.0, 0.0, 1.0);
      const double weight_risk =
          std::clamp((opt->direct_neural_last_raw_traj_weight_sum_ - 4.0) / 4.0, 0.0, 1.0);
      const double combined_risk =
          std::clamp(0.35 * support_risk + 0.35 * distance_risk + 0.15 * sample_risk + 0.15 * weight_risk, 0.0, 1.0);
      adaptive_scale = std::max(0.60, 1.0 - 0.35 * combined_risk);
    }
    const double effective_ctrl_point_step = base_ctrl_point_step * adaptive_scale;
    if (adaptive_scale < 0.999)
    {
      RCLCPP_INFO_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Adaptive direct-neural stepbound active. base=%.3f effective=%.3f scale=%.3f samples=%d min_distance=%.3f mean_support=%.3f raw_traj_weight_sum=%.3f",
          base_ctrl_point_step,
          effective_ctrl_point_step,
          adaptive_scale,
          opt->direct_neural_last_active_sample_count_,
          opt->direct_neural_last_min_distance_,
          opt->direct_neural_last_mean_support_,
          opt->direct_neural_last_raw_traj_weight_sum_);
    }

    return effective_ctrl_point_step / max_direction_norm;
  }

  // 利用combineCostRebound计算损失
  double BsplineOptimizer::costFunctionRebound(void *func_data, const double *x, double *grad, const int n)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);

    double cost;
    opt->combineCostRebound(x, grad, cost, n);

    opt->iter_num_ += 1;
    return cost;
  }

  // 利用combineCostRefine计算优化后的损失
  double BsplineOptimizer::costFunctionRefine(void *func_data, const double *x, double *grad, const int n)
  {
    BsplineOptimizer *opt = reinterpret_cast<BsplineOptimizer *>(func_data);

    double cost;
    opt->combineCostRefine(x, grad, cost, n);

    opt->iter_num_ += 1;
    return cost;
  }

  // 几个计算损失的函数
  void BsplineOptimizer::calcSwarmCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient)
  {
    cost = 0.0;
    int end_idx = q.cols() - order_ - (double)(q.cols() - 2 * order_) * 1.0 / 3.0; // Only check the first 2/3 points
    const double CLEARANCE = swarm_clearance_ * 2;
    double t_now = rclcpp::Clock().now().seconds();
    constexpr double a = 2.0, b = 1.0, inv_a2 = 1 / a / a, inv_b2 = 1 / b / b;

    for (int i = order_; i < end_idx; i++)
    {
      double glb_time = t_now + ((double)(order_ - 1) / 2 + (i - order_ + 1)) * bspline_interval_;

      for (size_t id = 0; id < swarm_trajs_->size(); id++)
      {
        if ((swarm_trajs_->at(id).drone_id != (int)id) || swarm_trajs_->at(id).drone_id == drone_id_)
        {
          continue;
        }

        double traj_i_satrt_time = swarm_trajs_->at(id).start_time_.seconds();
        if (glb_time < traj_i_satrt_time + swarm_trajs_->at(id).duration_ - 0.1)
        {
          /* def cost=(c-sqrt([Q-O]'D[Q-O]))^2, D=[1/b^2,0,0;0,1/b^2,0;0,0,1/a^2] */
          Eigen::Vector3d swarm_prid = swarm_trajs_->at(id).position_traj_.evaluateDeBoorT(glb_time - traj_i_satrt_time);
          Eigen::Vector3d dist_vec = cps_.points.col(i) - swarm_prid;
          double ellip_dist = sqrt(dist_vec(2) * dist_vec(2) * inv_a2 + (dist_vec(0) * dist_vec(0) + dist_vec(1) * dist_vec(1)) * inv_b2);
          double dist_err = CLEARANCE - ellip_dist;

          Eigen::Vector3d dist_grad = cps_.points.col(i) - swarm_prid;
          Eigen::Vector3d Coeff;
          Coeff(0) = -2 * (CLEARANCE / ellip_dist - 1) * inv_b2;
          Coeff(1) = Coeff(0);
          Coeff(2) = -2 * (CLEARANCE / ellip_dist - 1) * inv_a2;

          if (dist_err < 0)
          {
            /* do nothing */
          }
          else
          {
            cost += pow(dist_err, 2);
            gradient.col(i) += (Coeff.array() * dist_grad.array()).matrix();
          }

          if (min_ellip_dist_ > dist_err)
          {
            min_ellip_dist_ = dist_err;
          }
        }
      }
    }
  }

  void BsplineOptimizer::calcMovingObjCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient)
  {
    cost = 0.0;
    int end_idx = q.cols() - order_;
    constexpr double CLEARANCE = 1.5;
    double t_now = rclcpp::Clock().now().seconds();

    for (int i = order_; i < end_idx; i++)
    {
      double time = ((double)(order_ - 1) / 2 + (i - order_ + 1)) * bspline_interval_;

      for (int id = 0; id < moving_objs_->getObjNums(); id++)
      {
        Eigen::Vector3d obj_prid = moving_objs_->evaluateConstVel(id, t_now + time);
        double dist = (cps_.points.col(i) - obj_prid).norm();
        // cout /*<< "cps_.points.col(i)=" << cps_.points.col(i).transpose()*/ << " moving_objs_=" << obj_prid.transpose() << " dist=" << dist << endl;
        double dist_err = CLEARANCE - dist;
        Eigen::Vector3d dist_grad = (cps_.points.col(i) - obj_prid).normalized();

        if (dist_err < 0)
        {
          /* do nothing */
        }
        else
        {
          cost += pow(dist_err, 2);
          gradient.col(i) += -2.0 * dist_err * dist_grad;
        }
      }
      // cout << "time=" << time << " i=" << i << " order_=" << order_ << " end_idx=" << end_idx << endl;
      // cout << "--" << endl;
    }
    // cout << "---------------" << endl;
  }

  void BsplineOptimizer::calcDistanceCostRebound(const Eigen::MatrixXd &q, double &cost,
                                                 Eigen::MatrixXd &gradient, int iter_num, double smoothness_cost)
  {
    static rclcpp::Clock direct_only_throttle_clock(RCL_STEADY_TIME);
    static rclcpp::Clock direct_warmup_throttle_clock(RCL_STEADY_TIME);
    cost = 0.0;
    bool direct_term_applied = false;
    if (use_direct_neural_obstacle_term_)
    {
      double direct_cost = 0.0;
      Eigen::MatrixXd direct_gradient = Eigen::MatrixXd::Zero(gradient.rows(), gradient.cols());
      if (calcDirectNeuralObstacleCost(q, direct_cost, direct_gradient))
      {
        const double activation_scale = directNeuralActivationScale(iter_num);
        if (activation_scale > 1.0e-6)
        {
          cost += activation_scale * direct_cost;
          gradient += activation_scale * direct_gradient;
          if (activation_scale < 0.999)
          {
            RCLCPP_INFO_THROTTLE(
                rclcpp::get_logger("direct_neural_obstacle"),
                direct_warmup_throttle_clock,
                1000,
                "Direct neural obstacle warmup active. rebound_round=%d iter=%d activation_scale=%.3f",
                direct_neural_rebound_round_,
                iter_num,
                activation_scale);
          }
        }
        direct_term_applied = true;
      }
    }
    if (use_neural_obstacle_oracle_ && !neural_obstacle_constraints_ready_)
    {
      if (neural_obstacle_samples_.empty())
      {
        force_stop_type_ = DONT_STOP;
        if (direct_term_applied)
        {
          return;
        }
        return;
      }
      if (direct_term_applied)
      {
        RCLCPP_WARN_THROTTLE(
            rclcpp::get_logger("direct_neural_obstacle"),
            direct_only_throttle_clock,
            1000,
            "Sample-based neural obstacle constraints are unavailable; proceeding with direct neural obstacle term only.");
        force_stop_type_ = DONT_STOP;
        return;
      }
      force_stop_type_ = STOP_FOR_ERROR;
      return;
    }
    int end_idx = q.cols() - order_;
    double demarcation = cps_.clearance;
    double a = 3 * demarcation, b = -3 * pow(demarcation, 2), c = pow(demarcation, 3);

    force_stop_type_ = DONT_STOP;
    if (!use_neural_obstacle_oracle_ &&
        iter_num > 3 &&
        smoothness_cost / (cps_.size - 2 * order_) < 0.1) // 0.1 is an experimental value that indicates the trajectory is smooth enough.
    {
      check_collision_and_rebound();
    }

    /*** calculate distance cost and gradient ***/
    for (auto i = order_; i < end_idx; ++i)
    {
      for (size_t j = 0; j < cps_.direction[i].size(); ++j)
      {
        double dist = (cps_.points.col(i) - cps_.base_point[i][j]).dot(cps_.direction[i][j]);
        double dist_err = cps_.clearance - dist;
        Eigen::Vector3d dist_grad = cps_.direction[i][j];

        if (dist_err < 0)
        {
          /* do nothing */
        }
        else if (dist_err < demarcation)
        {
          cost += pow(dist_err, 3);
          gradient.col(i) += -3.0 * dist_err * dist_err * dist_grad;
        }
        else
        {
          cost += a * dist_err * dist_err + b * dist_err + c;
          gradient.col(i) += -(2.0 * a * dist_err + b) * dist_grad;
        }
      }
    }
  }

  double BsplineOptimizer::directNeuralActivationScale(int iter_num) const
  {
    const double initial_scale = std::clamp(direct_neural_warmup_initial_scale_, 0.0, 1.0);
    const int restart_warmup_rounds = std::max(0, direct_neural_restart_warmup_rounds_);
    const int warmup_iterations = std::max(0, direct_neural_warmup_iterations_);

    const double restart_progress =
        restart_warmup_rounds <= 0
            ? 1.0
            : smoothStep01(static_cast<double>(direct_neural_rebound_round_) /
                           static_cast<double>(restart_warmup_rounds));
    const double start_scale = initial_scale + (1.0 - initial_scale) * restart_progress;
    const double iteration_progress =
        warmup_iterations <= 0
            ? 1.0
            : smoothStep01(static_cast<double>(std::max(0, iter_num)) /
                           static_cast<double>(warmup_iterations));
    const double base_scale = start_scale + (1.0 - start_scale) * iteration_progress;
    const double retry_scale =
        std::pow(std::clamp(direct_neural_solver_retry_scale_, 0.0, 1.0),
                 std::max(0, direct_neural_solver_retry_level_));
    return base_scale * retry_scale;
  }

  bool BsplineOptimizer::calcDirectNeuralObstacleCost(const Eigen::MatrixXd &q,
                                                      double &cost,
                                                      Eigen::MatrixXd &gradient) const
  {
    struct DirectSampleEvaluation
    {
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW
      bool active{false};
      double distance{std::numeric_limits<double>::infinity()};
      double support{0.0};
      double raw_severity{0.0};
      double sample_u{0.0};
      double gradient_consistency{1.0};
      double gradient_consistency_scale{1.0};
      double local_cost{0.0};
      Eigen::Vector3d direction{Eigen::Vector3d::Zero()};
      Eigen::Vector3d local_gradient{Eigen::Vector3d::Zero()};
    };

    static rclcpp::Clock throttle_clock(RCL_STEADY_TIME);
    direct_neural_last_eval_active_ = false;
    direct_neural_last_active_sample_count_ = 0;
    direct_neural_last_min_distance_ = std::numeric_limits<double>::infinity();
    direct_neural_last_mean_support_ = 1.0;
    direct_neural_last_mean_traj_weight_ = 0.0;
    direct_neural_last_raw_traj_weight_sum_ = 0.0;
    if (!use_direct_neural_obstacle_term_)
    {
      return false;
    }
    if (!neural_field_runtime_ || !neural_field_runtime_->available())
    {
      RCLCPP_WARN_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term skipped: runtime unavailable.");
      return false;
    }
    if (!neural_field_runtime_->hasLatent())
    {
      RCLCPP_WARN_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term skipped: latent not ready.");
      return false;
    }
    if (!direct_neural_pose_ready_)
    {
      RCLCPP_WARN_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term skipped: pose context not ready.");
      return false;
    }

    const int end_idx = q.cols() - order_;
    if (end_idx <= order_)
    {
      return false;
    }

    const int direct_sample_limit = std::max(1, direct_neural_max_samples_);
    const int candidate_count = std::max(0, end_idx - order_);
    const int sample_count = std::min(candidate_count, direct_sample_limit);
    if (sample_count <= 0)
    {
      return false;
    }
    std::vector<Eigen::Vector3d> sampled_world_points;
    std::vector<double> sampled_u_values;
    sampled_world_points.reserve(static_cast<size_t>(sample_count));
    sampled_u_values.reserve(static_cast<size_t>(sample_count));

    const double query_dt = std::max(1.0e-3, direct_neural_query_dt_);
    UniformBspline traj(q, order_, bspline_interval_);
    const Eigen::VectorXd traj_knot = traj.getKnot();
    const double traj_duration = std::max(0.0, traj.getTimeSum());
    if (traj_duration > 1.0e-6)
    {
      const int time_sample_count =
          std::max(2, static_cast<int>(std::ceil(traj_duration / query_dt)) + 1);
      const double time_sample_scale = std::max(1.0e-3, direct_neural_time_sample_scale_);
      const int scaled_time_sample_count =
          std::max(2, static_cast<int>(std::ceil(static_cast<double>(time_sample_count) * time_sample_scale)));
      const int capped_sample_count = std::min(sample_count, scaled_time_sample_count);
      for (int k = 0; k < capped_sample_count; ++k)
      {
        const double alpha =
            capped_sample_count <= 1 ? 0.0 : static_cast<double>(k) / static_cast<double>(capped_sample_count - 1);
        const double t = std::min(traj_duration, alpha * traj_duration);
        const Eigen::Vector3d world_point = traj.evaluateDeBoorT(t);
        sampled_world_points.push_back(world_point);
        sampled_u_values.push_back(t + traj_knot(order_));
      }
    }

    if (sampled_world_points.empty())
    {
      if (sample_count == candidate_count)
      {
        for (int i = order_; i < end_idx; ++i)
        {
          sampled_world_points.push_back(q.col(i));
          sampled_u_values.push_back(traj_knot(i));
        }
      }
      else
      {
        const double stride =
            static_cast<double>(std::max(1, candidate_count - 1)) / static_cast<double>(std::max(1, sample_count - 1));
        for (int k = 0; k < sample_count; ++k)
        {
          int idx = order_ + static_cast<int>(std::round(static_cast<double>(k) * stride));
          idx = std::clamp(idx, order_, end_idx - 1);
          if (sampled_world_points.empty() || (sampled_world_points.back() - q.col(idx)).norm() > 1.0e-9)
          {
            sampled_world_points.push_back(q.col(idx));
            sampled_u_values.push_back(traj_knot(idx));
          }
        }
      }
    }
    Eigen::MatrixXd body_points(3, static_cast<Eigen::Index>(sampled_world_points.size()));
    const Eigen::Matrix3d world_to_body = direct_neural_world_orientation_.toRotationMatrix().transpose();
    for (size_t s = 0; s < sampled_world_points.size(); ++s)
    {
      const Eigen::Vector3d world_point = sampled_world_points[s];
      body_points.col(static_cast<Eigen::Index>(s)) = world_to_body * (world_point - direct_neural_world_position_);
    }
    NeuralFieldQueryResult result;
    if (!neural_field_runtime_->queryDistanceGradientSupport(body_points, result))
    {
      RCLCPP_WARN_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term skipped: runtime query failed.");
      return false;
    }
    if (result.distances.size() != sampled_world_points.size() ||
        result.supports.size() != sampled_world_points.size() ||
        result.gradients.size() != sampled_world_points.size())
    {
      RCLCPP_WARN_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term skipped: runtime output size mismatch distances=%zu supports=%zu gradients=%zu expected=%zu.",
          result.distances.size(),
          result.supports.size(),
          result.gradients.size(),
          sampled_world_points.size());
      return false;
    }
    cost = 0.0;
    gradient.setZero();
    const double demarcation = cps_.clearance;
    const double a = 3 * demarcation;
    const double b = -3 * std::pow(demarcation, 2);
    const double c = std::pow(demarcation, 3);
    const double reliability_discount = std::max(0.0, direct_neural_reliability_penalty_);
    const double direct_weight = std::max(0.0, direct_neural_weight_scale_);
    const double support_target = std::clamp(direct_neural_support_target_, 0.0, 1.0);
    const double support_gain = std::max(1.0e-3, direct_neural_support_gain_);
    const double distance_gate = std::max(0.0, direct_neural_distance_gate_);
    const double distance_gate_scale = std::max(1.0e-3, direct_neural_distance_gate_scale_);
    const double error_soft_cap = std::max(0.0, direct_neural_error_soft_cap_);
    const double gradient_cap = std::max(1.0e-6, direct_neural_gradient_cap_);
    const double trajectory_smoothing = std::clamp(direct_neural_trajectory_smoothing_, 0.0, 1.0);
    const double trajectory_weight_soft_cap = std::max(0.0, direct_neural_trajectory_weight_soft_cap_);
    const double tail_weight_scale = std::clamp(direct_neural_tail_weight_scale_, 0.0, 1.0);
    const double gradient_consistency_target = std::clamp(direct_neural_gradient_consistency_target_, -1.0, 1.0);
    const double gradient_consistency_min_scale = std::clamp(direct_neural_gradient_consistency_min_scale_, 0.0, 1.0);
    const double severity_scale = std::max({1.0e-3, demarcation, error_soft_cap});
    const double traj_u_start = traj_knot(order_);
    const double traj_u_span = std::max(1.0e-6, traj_knot(q.cols()) - traj_u_start);
    std::vector<DirectSampleEvaluation, Eigen::aligned_allocator<DirectSampleEvaluation>> sample_evals(
        sampled_world_points.size());
    std::vector<double> sample_trajectory_weights(sample_evals.size(), 0.0);
    int active_sample_count = 0;
    double min_distance = std::numeric_limits<double>::infinity();
    double support_sum = 0.0;
    double trajectory_weight_sum = 0.0;
    double raw_trajectory_weight_sum = 0.0;

    for (size_t s = 0; s < sampled_world_points.size(); ++s)
    {
      const double distance = result.distances[s];
      const double support = std::clamp(result.supports[s], 0.0, 1.0);
      const Eigen::Vector3d grad_body = result.gradients[s];
      if (!std::isfinite(distance) || !std::isfinite(support) || !grad_body.allFinite())
      {
        continue;
      }

      const Eigen::Vector3d grad_world = direct_neural_world_orientation_ * grad_body;
      const double grad_norm = grad_world.norm();
      if (grad_norm <= 1.0e-6)
      {
        continue;
      }

      const double support_deficit = std::max(0.0, support_target - support);
      const double support_discount =
          reliability_discount * (1.0 - std::exp(-support_gain * support_deficit));
      const double gate_deficit = std::max(0.0, distance_gate - distance);
      const double distance_discount_gate =
          1.0 - std::exp(-gate_deficit / distance_gate_scale);
      const double effective_clearance =
          distance - distance_discount_gate * support_discount;
      const double dist_err = cps_.clearance - effective_clearance;
      if (dist_err <= 0.0)
      {
        continue;
      }

      const Eigen::Vector3d direction = grad_world / grad_norm;
      const double shaped_dist_err = softCapValue(dist_err, error_soft_cap);
      const double shaped_dist_err_slope = softCapSlope(dist_err, error_soft_cap);
      if (shaped_dist_err <= 0.0 || shaped_dist_err_slope <= 1.0e-6)
      {
        continue;
      }

      double sample_cost = 0.0;
      double sample_grad_coeff = 0.0;
      if (shaped_dist_err < demarcation)
      {
        sample_cost = direct_weight * std::pow(shaped_dist_err, 3);
        sample_grad_coeff = direct_weight * 3.0 * shaped_dist_err * shaped_dist_err * shaped_dist_err_slope;
      }
      else
      {
        sample_cost = direct_weight * (a * shaped_dist_err * shaped_dist_err + b * shaped_dist_err + c);
        sample_grad_coeff = direct_weight * (2.0 * a * shaped_dist_err + b) * shaped_dist_err_slope;
      }

      sample_evals[s].active = true;
      sample_evals[s].distance = distance;
      sample_evals[s].support = support;
      sample_evals[s].raw_severity = std::clamp(shaped_dist_err / severity_scale, 0.0, 1.0);
      sample_evals[s].sample_u = std::clamp(sampled_u_values[s], traj_knot(order_), traj_knot(q.cols()));
      sample_evals[s].local_cost = sample_cost;
      sample_evals[s].direction = direction;
      sample_evals[s].local_gradient = smoothCapGradient(-sample_grad_coeff * direction, gradient_cap);
    }
    double gradient_consistency_sum = 0.0;
    int gradient_consistency_count = 0;
    for (size_t s = 0; s < sample_evals.size(); ++s)
    {
      auto &sample_eval = sample_evals[s];
      if (!sample_eval.active)
      {
        continue;
      }

      double cosine_sum = 0.0;
      double cosine_weight_sum = 0.0;
      for (int direction_sign : {-1, 1})
      {
        int idx = static_cast<int>(s) + direction_sign;
        while (idx >= 0 && idx < static_cast<int>(sample_evals.size()))
        {
          const auto &neighbor = sample_evals[static_cast<size_t>(idx)];
          if (neighbor.active)
          {
            const double cosine =
                std::clamp(sample_eval.direction.dot(neighbor.direction), -1.0, 1.0);
            const double weight = 0.5 * (sample_eval.support + neighbor.support) + 0.5;
            cosine_sum += weight * cosine;
            cosine_weight_sum += weight;
            break;
          }
          idx += direction_sign;
        }
      }

      const double local_consistency =
          cosine_weight_sum > 1.0e-6 ? cosine_sum / cosine_weight_sum : 1.0;
      double consistency_progress = 1.0;
      if (gradient_consistency_target < 0.999999)
      {
        consistency_progress =
            std::clamp((local_consistency - gradient_consistency_target) /
                           (1.0 - gradient_consistency_target),
                       0.0,
                       1.0);
      }
      const double consistency_scale =
          gradient_consistency_min_scale +
          (1.0 - gradient_consistency_min_scale) * smoothStep01(consistency_progress);
      sample_eval.gradient_consistency = local_consistency;
      sample_eval.gradient_consistency_scale = consistency_scale;
      gradient_consistency_sum += local_consistency;
      ++gradient_consistency_count;
    }
    for (size_t s = 0; s < sample_evals.size(); ++s)
    {
      const auto &sample_eval = sample_evals[s];
      if (!sample_eval.active)
      {
        continue;
      }

      const double raw_severity = sample_eval.raw_severity;
      double smooth_severity_sum = 0.0;
      double smooth_severity_weight = 0.0;
      for (int delta = -1; delta <= 1; ++delta)
      {
        const int idx = static_cast<int>(s) + delta;
        if (idx < 0 || idx >= static_cast<int>(sample_evals.size()))
        {
          continue;
        }
        const double kernel = (delta == 0) ? 2.0 : 1.0;
        smooth_severity_sum += kernel * sample_evals[static_cast<size_t>(idx)].raw_severity;
        smooth_severity_weight += kernel;
      }
      const double smooth_severity =
          smooth_severity_weight > 1.0e-6 ? smooth_severity_sum / smooth_severity_weight : raw_severity;
      const double envelope = raw_severity * smooth_severity;
      const double progress =
          std::clamp((sample_eval.sample_u - traj_u_start) / traj_u_span, 0.0, 1.0);
      const double position_weight =
          tail_weight_scale + (1.0 - tail_weight_scale) * (1.0 - smoothStep01(progress));
      const double trajectory_weight =
          ((1.0 - trajectory_smoothing) + trajectory_smoothing * envelope) *
          position_weight *
          sample_eval.gradient_consistency_scale;
      if (trajectory_weight <= 1.0e-6)
      {
        continue;
      }

      sample_trajectory_weights[s] = trajectory_weight;
      raw_trajectory_weight_sum += trajectory_weight;
    }

    const double aggregate_scale = softCapAggregateScale(raw_trajectory_weight_sum, trajectory_weight_soft_cap);
    for (size_t s = 0; s < sample_evals.size(); ++s)
    {
      const auto &sample_eval = sample_evals[s];
      const double trajectory_weight = aggregate_scale * sample_trajectory_weights[s];
      if (!sample_eval.active || trajectory_weight <= 1.0e-6)
      {
        continue;
      }

      min_distance = std::min(min_distance, sample_eval.distance);
      support_sum += sample_eval.support;
      trajectory_weight_sum += trajectory_weight;
      ++active_sample_count;
      cost += trajectory_weight * sample_eval.local_cost;

      const Eigen::Vector3d sample_gradient = trajectory_weight * sample_eval.local_gradient;
      const double sample_u = sample_eval.sample_u;
      const int span = findKnotSpan(traj_knot, static_cast<int>(q.cols()), order_, sample_u);
      const std::vector<double> basis = evaluateNonZeroBasis(traj_knot, span, order_, sample_u);
      double valid_weight_sum = 0.0;
      for (int local = 0; local <= order_; ++local)
      {
        const int idx = span - order_ + local;
        const double weight = basis[static_cast<size_t>(local)];
        if (idx >= order_ && idx < end_idx)
        {
          valid_weight_sum += weight;
        }
      }
      if (valid_weight_sum <= 1.0e-6)
      {
        const int fallback_idx = std::clamp(span - order_ / 2, order_, end_idx - 1);
        gradient.col(fallback_idx) += sample_gradient;
      }
      else
      {
        for (int local = 0; local <= order_; ++local)
        {
          const int idx = span - order_ + local;
          const double weight = basis[static_cast<size_t>(local)];
          if (idx < order_ || idx >= end_idx)
          {
            continue;
          }
          gradient.col(idx) += (weight / valid_weight_sum) * sample_gradient;
        }
      }
    }
    if (active_sample_count > 0)
    {
      direct_neural_last_eval_active_ = true;
      direct_neural_last_active_sample_count_ = active_sample_count;
      direct_neural_last_min_distance_ = min_distance;
      direct_neural_last_mean_support_ = support_sum / static_cast<double>(active_sample_count);
      direct_neural_last_mean_traj_weight_ = trajectory_weight_sum / static_cast<double>(active_sample_count);
      direct_neural_last_raw_traj_weight_sum_ = raw_trajectory_weight_sum;
      RCLCPP_INFO_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term active. samples=%d min_distance=%.3f mean_support=%.3f mean_traj_weight=%.3f mean_grad_consistency=%.3f aggregate_scale=%.3f raw_traj_weight_sum=%.3f",
          active_sample_count,
          min_distance,
          direct_neural_last_mean_support_,
          direct_neural_last_mean_traj_weight_,
          gradient_consistency_count > 0 ? gradient_consistency_sum / static_cast<double>(gradient_consistency_count) : 1.0,
          aggregate_scale,
          raw_trajectory_weight_sum);
    }
    else
    {
      RCLCPP_INFO_THROTTLE(
          rclcpp::get_logger("direct_neural_obstacle"),
          throttle_clock,
          1000,
          "Direct neural obstacle term evaluated but produced no active penalties. samples=%zu",
          sampled_world_points.size());
    }

    return true;
  }

  void BsplineOptimizer::calcNeuralGuidanceCost(const Eigen::MatrixXd &q, double &cost,
                                                Eigen::MatrixXd &gradient)
  {
    cost = 0.0;
    if (use_neural_obstacle_oracle_)
    {
      return;
    }
    if (!use_neural_guidance_ || neural_obstacle_samples_.empty())
    {
      return;
    }

    int end_idx = q.cols() - order_;
    const double penalty_cap = std::max(neural_guidance_min_penalty_, neural_guidance_penalty_cap_);
    const double softness = std::max(1.0e-3, neural_guidance_softness_);
    const double max_dist_err = std::max(0.0, neural_guidance_max_dist_err_);
    const double query_distance_scale = std::max(1.0e-3, neural_guidance_query_distance_scale_);
    std::vector<const NeuralObstacleSample *> indexed_samples;
    if (use_indexed_neural_guidance_)
    {
      indexed_samples.assign(std::max(0, end_idx - order_), nullptr);
      for (const auto &sample : neural_obstacle_samples_)
      {
        if (sample.support < neural_obstacle_min_support_)
        {
          continue;
        }
        if (sample.control_point_index < 0 ||
            sample.control_point_index >= static_cast<int>(indexed_samples.size()))
        {
          continue;
        }
        indexed_samples[static_cast<size_t>(sample.control_point_index)] = &sample;
      }
    }

    for (auto i = order_; i < end_idx; ++i)
    {
      const Eigen::Vector3d ctrl_point = q.col(i);
      double best_dist = std::numeric_limits<double>::infinity();
      Eigen::Vector3d best_direction = Eigen::Vector3d::Zero();
      const NeuralObstacleSample *best_sample = nullptr;
      bool found_candidate = false;
      double contribution_scale = 1.0;
      int local_control_point_index = i - order_;
      double aligned_dist = std::numeric_limits<double>::infinity();
      Eigen::Vector3d aligned_direction = Eigen::Vector3d::Zero();
      double aligned_weight_scale = 1.0;
      const NeuralObstacleSample *aligned_sample_ptr = nullptr;
      bool have_aligned_candidate = false;

      if (use_indexed_neural_guidance_ &&
          local_control_point_index >= 0 &&
          local_control_point_index < static_cast<int>(indexed_samples.size()))
      {
        const NeuralObstacleSample *aligned_sample =
            indexed_samples[static_cast<size_t>(local_control_point_index)];
        if (aligned_sample != nullptr &&
            aligned_sample->support >= neural_obstacle_min_support_ &&
            aligned_sample->penalty >= indexed_guidance_min_penalty_ &&
            (ctrl_point - aligned_sample->query_point).norm() <= indexed_guidance_max_alignment_distance_)
        {
          aligned_dist = (ctrl_point - aligned_sample->boundary_point).dot(aligned_sample->direction);
          aligned_direction = aligned_sample->direction;
          aligned_weight_scale = aligned_sample->weight_scale;
          aligned_sample_ptr = aligned_sample;
          have_aligned_candidate = true;
        }
      }

      for (const auto &sample : neural_obstacle_samples_)
      {
        if (sample.support < neural_obstacle_min_support_)
        {
          continue;
        }
        if ((ctrl_point - sample.query_point).norm() > neural_guidance_max_sample_distance_)
        {
          continue;
        }

        double dist = (ctrl_point - sample.boundary_point).dot(sample.direction);
        if (dist < best_dist)
        {
          best_dist = dist;
          best_direction = sample.direction;
          contribution_scale = sample.weight_scale;
          best_sample = &sample;
          found_candidate = true;
        }
      }

      if (have_aligned_candidate)
      {
        if (!found_candidate || aligned_dist >= best_dist - indexed_guidance_max_distance_gap_)
        {
          best_dist = aligned_dist;
          best_direction = aligned_direction;
          found_candidate = true;
          contribution_scale = aligned_weight_scale * indexed_neural_guidance_weight_scale_;
          best_sample = aligned_sample_ptr;
        }
      }

      if (!found_candidate || best_sample == nullptr)
      {
        continue;
      }

      double dist_err = cps_.clearance - best_dist;
      if (dist_err < 0.0)
      {
        continue;
      }
      if (max_dist_err > 1.0e-6)
      {
        dist_err = std::min(dist_err, max_dist_err);
      }

      double query_distance = (ctrl_point - best_sample->query_point).norm();
      double proximity_scale = std::exp(-query_distance / query_distance_scale);
      double penalty_scale = std::clamp(best_sample->penalty / penalty_cap, 0.0, 1.0);
      double guidance_scale = contribution_scale * proximity_scale * penalty_scale;
      if (guidance_scale <= 1.0e-6)
      {
        continue;
      }

      double denom = dist_err + softness;
      double local_cost = guidance_scale * dist_err * dist_err / denom;
      double local_grad_coeff = guidance_scale * dist_err * (dist_err + 2.0 * softness) / (denom * denom);
      cost += local_cost;
      gradient.col(i) += -local_grad_coeff * best_direction;
    }
  }

  void BsplineOptimizer::calcFitnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient)
  {

    cost = 0.0;

    int end_idx = q.cols() - order_;

    // def: f = |x*v|^2/a^2 + |x×v|^2/b^2
    double a2 = 25, b2 = 1;
    for (auto i = order_ - 1; i < end_idx + 1; ++i)
    {
      Eigen::Vector3d x = (q.col(i - 1) + 4 * q.col(i) + q.col(i + 1)) / 6.0 - ref_pts_[i - 1];
      Eigen::Vector3d v = (ref_pts_[i] - ref_pts_[i - 2]).normalized();

      double xdotv = x.dot(v);
      Eigen::Vector3d xcrossv = x.cross(v);

      double f = pow((xdotv), 2) / a2 + pow(xcrossv.norm(), 2) / b2;
      cost += f;

      Eigen::Matrix3d m;
      m << 0, -v(2), v(1), v(2), 0, -v(0), -v(1), v(0), 0;
      Eigen::Vector3d df_dx = 2 * xdotv / a2 * v + 2 / b2 * m * xcrossv;

      gradient.col(i - 1) += df_dx / 6;
      gradient.col(i) += 4 * df_dx / 6;
      gradient.col(i + 1) += df_dx / 6;
    }
  }

  void BsplineOptimizer::calcSmoothnessCost(const Eigen::MatrixXd &q, double &cost,
                                            Eigen::MatrixXd &gradient, bool falg_use_jerk /* = true*/)
  {

    cost = 0.0;

    if (falg_use_jerk)
    {
      Eigen::Vector3d jerk, temp_j;

      for (int i = 0; i < q.cols() - 3; i++)
      {
        /* evaluate jerk */
        jerk = q.col(i + 3) - 3 * q.col(i + 2) + 3 * q.col(i + 1) - q.col(i);
        cost += jerk.squaredNorm();
        temp_j = 2.0 * jerk;
        /* jerk gradient */
        gradient.col(i + 0) += -temp_j;
        gradient.col(i + 1) += 3.0 * temp_j;
        gradient.col(i + 2) += -3.0 * temp_j;
        gradient.col(i + 3) += temp_j;
      }
    }
    else
    {
      Eigen::Vector3d acc, temp_acc;

      for (int i = 0; i < q.cols() - 2; i++)
      {
        /* evaluate acc */
        acc = q.col(i + 2) - 2 * q.col(i + 1) + q.col(i);
        cost += acc.squaredNorm();
        temp_acc = 2.0 * acc;
        /* acc gradient */
        gradient.col(i + 0) += temp_acc;
        gradient.col(i + 1) += -2.0 * temp_acc;
        gradient.col(i + 2) += temp_acc;
      }
    }
  }

  void BsplineOptimizer::calcTerminalCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient)
  {
    cost = 0.0;

    // zero cost and gradient in hard constraints
    Eigen::Vector3d q_3, q_2, q_1, dq;
    q_3 = q.col(q.cols() - 3);
    q_2 = q.col(q.cols() - 2);
    q_1 = q.col(q.cols() - 1);

    dq = 1 / 6.0 * (q_3 + 4 * q_2 + q_1) - local_target_pt_;
    cost += dq.squaredNorm();

    gradient.col(q.cols() - 3) += 2 * dq * (1 / 6.0);
    gradient.col(q.cols() - 2) += 2 * dq * (4 / 6.0);
    gradient.col(q.cols() - 1) += 2 * dq * (1 / 6.0);
  }

  void BsplineOptimizer::calcFeasibilityCost(const Eigen::MatrixXd &q, double &cost,
                                             Eigen::MatrixXd &gradient)
  {

    // #define SECOND_DERIVATIVE_CONTINOUS

#ifdef SECOND_DERIVATIVE_CONTINOUS

    cost = 0.0;
    double demarcation = 1.0; // 1m/s, 1m/s/s
    double ar = 3 * demarcation, br = -3 * pow(demarcation, 2), cr = pow(demarcation, 3);
    double al = ar, bl = -br, cl = cr;

    /* abbreviation */
    double ts, ts_inv2, ts_inv3;
    ts = bspline_interval_;
    ts_inv2 = 1 / ts / ts;
    ts_inv3 = 1 / ts / ts / ts;

    /* velocity feasibility */
    for (int i = 0; i < q.cols() - 1; i++)
    {
      Eigen::Vector3d vi = (q.col(i + 1) - q.col(i)) / ts;

      for (int j = 0; j < 3; j++)
      {
        if (vi(j) > max_vel_ + demarcation)
        {
          double diff = vi(j) - max_vel_;
          cost += (ar * diff * diff + br * diff + cr) * ts_inv3; // multiply ts_inv3 to make vel and acc has similar magnitude

          double grad = (2.0 * ar * diff + br) / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) > max_vel_)
        {
          double diff = vi(j) - max_vel_;
          cost += pow(diff, 3) * ts_inv3;
          ;

          double grad = 3 * diff * diff / ts * ts_inv3;
          ;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) < -(max_vel_ + demarcation))
        {
          double diff = vi(j) + max_vel_;
          cost += (al * diff * diff + bl * diff + cl) * ts_inv3;

          double grad = (2.0 * al * diff + bl) / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else if (vi(j) < -max_vel_)
        {
          double diff = vi(j) + max_vel_;
          cost += -pow(diff, 3) * ts_inv3;

          double grad = -3 * diff * diff / ts * ts_inv3;
          gradient(j, i + 0) += -grad;
          gradient(j, i + 1) += grad;
        }
        else
        {
          /* nothing happened */
        }
      }
    }

    /* acceleration feasibility */
    for (int i = 0; i < q.cols() - 2; i++)
    {
      Eigen::Vector3d ai = (q.col(i + 2) - 2 * q.col(i + 1) + q.col(i)) * ts_inv2;

      for (int j = 0; j < 3; j++)
      {
        if (ai(j) > max_acc_ + demarcation)
        {
          double diff = ai(j) - max_acc_;
          cost += ar * diff * diff + br * diff + cr;

          double grad = (2.0 * ar * diff + br) * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) > max_acc_)
        {
          double diff = ai(j) - max_acc_;
          cost += pow(diff, 3);

          double grad = 3 * diff * diff * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) < -(max_acc_ + demarcation))
        {
          double diff = ai(j) + max_acc_;
          cost += al * diff * diff + bl * diff + cl;

          double grad = (2.0 * al * diff + bl) * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else if (ai(j) < -max_acc_)
        {
          double diff = ai(j) + max_acc_;
          cost += -pow(diff, 3);

          double grad = -3 * diff * diff * ts_inv2;
          gradient(j, i + 0) += grad;
          gradient(j, i + 1) += -2 * grad;
          gradient(j, i + 2) += grad;
        }
        else
        {
          /* nothing happened */
        }
      }
    }

#else

    cost = 0.0;
    /* abbreviation */
    double ts, /*vm2, am2, */ ts_inv2;
    // vm2 = max_vel_ * max_vel_;
    // am2 = max_acc_ * max_acc_;

    ts = bspline_interval_;
    ts_inv2 = 1 / ts / ts;

    /* velocity feasibility */
    for (int i = 0; i < q.cols() - 1; i++)
    {
      Eigen::Vector3d vi = (q.col(i + 1) - q.col(i)) / ts;

      // cout << "temp_v * vi=" ;
      for (int j = 0; j < 3; j++)
      {
        if (vi(j) > max_vel_)
        {
          // cout << "zx-todo VEL" << endl;
          // cout << vi(j) << endl;
          cost += pow(vi(j) - max_vel_, 2) * ts_inv2; // multiply ts_inv3 to make vel and acc has similar magnitude

          gradient(j, i + 0) += -2 * (vi(j) - max_vel_) / ts * ts_inv2;
          gradient(j, i + 1) += 2 * (vi(j) - max_vel_) / ts * ts_inv2;
        }
        else if (vi(j) < -max_vel_)
        {
          cost += pow(vi(j) + max_vel_, 2) * ts_inv2;

          gradient(j, i + 0) += -2 * (vi(j) + max_vel_) / ts * ts_inv2;
          gradient(j, i + 1) += 2 * (vi(j) + max_vel_) / ts * ts_inv2;
        }
        else
        {
          /* code */
        }
      }
    }

    /* acceleration feasibility */
    for (int i = 0; i < q.cols() - 2; i++)
    {
      Eigen::Vector3d ai = (q.col(i + 2) - 2 * q.col(i + 1) + q.col(i)) * ts_inv2;

      // cout << "temp_a * ai=" ;
      for (int j = 0; j < 3; j++)
      {
        if (ai(j) > max_acc_)
        {
          // cout << "zx-todo ACC" << endl;
          // cout << ai(j) << endl;
          cost += pow(ai(j) - max_acc_, 2);

          gradient(j, i + 0) += 2 * (ai(j) - max_acc_) * ts_inv2;
          gradient(j, i + 1) += -4 * (ai(j) - max_acc_) * ts_inv2;
          gradient(j, i + 2) += 2 * (ai(j) - max_acc_) * ts_inv2;
        }
        else if (ai(j) < -max_acc_)
        {
          cost += pow(ai(j) + max_acc_, 2);

          gradient(j, i + 0) += 2 * (ai(j) + max_acc_) * ts_inv2;
          gradient(j, i + 1) += -4 * (ai(j) + max_acc_) * ts_inv2;
          gradient(j, i + 2) += 2 * (ai(j) + max_acc_) * ts_inv2;
        }
        else
        {
          /* code */
        }
      }
      // cout << endl;
    }

#endif
  }
  /*                    上面七个都是计算损失的函数           */

  // 检查是否有障碍物？
  bool BsplineOptimizer::check_collision_and_rebound(void)
  {
    if (use_neural_obstacle_oracle_)
    {
      std::vector<std::pair<int, int>> violating_segments;
      if (!assignNeuralObstacleConstraints(cps_.points, &violating_segments))
      {
        force_stop_type_ = STOP_FOR_ERROR;
        return false;
      }
      if (!violating_segments.empty())
      {
        preconditionNeuralTrajectory(cps_.points);
        violating_segments.clear();
        if (!assignNeuralObstacleConstraints(cps_.points, &violating_segments))
        {
          force_stop_type_ = STOP_FOR_ERROR;
          return false;
        }
      }
      if (!violating_segments.empty())
      {
        force_stop_type_ = STOP_FOR_REBOUND;
        return true;
      }
      return false;
    }

    int end_idx = cps_.size - order_;

    /*** Check and segment the initial trajectory according to obstacles ***/
    int in_id, out_id;
    vector<std::pair<int, int>> segment_ids;
    bool flag_new_obs_valid = false;
    int i_end = end_idx - (end_idx - order_) / 3;
    for (int i = order_ - 1; i <= i_end; ++i)
    {

      bool occ = grid_map_->getInflateOccupancy(cps_.points.col(i));

      /*** check if the new collision will be valid ***/
      if (occ)
      {
        for (size_t k = 0; k < cps_.direction[i].size(); ++k)
        {
          cout.precision(2);
          if ((cps_.points.col(i) - cps_.base_point[i][k]).dot(cps_.direction[i][k]) < 1 * grid_map_->getResolution()) // current point is outside all the collision_points.
          {
            occ = false; // Not really takes effect, just for better hunman understanding.
            break;
          }
        }
      }

      if (occ)
      {
        flag_new_obs_valid = true;

        int j;
        for (j = i - 1; j >= 0; --j)
        {
          occ = grid_map_->getInflateOccupancy(cps_.points.col(j));
          if (!occ)
          {
            in_id = j;
            break;
          }
        }
        if (j < 0) // fail to get the obs free point
        {
          RCLCPP_ERROR(rclcpp::get_logger("check_collision_and_rebound"), "ERROR! the drone is in obstacle. This should not happen.");
          in_id = 0;
        }

        for (j = i + 1; j < cps_.size; ++j)
        {
          occ = grid_map_->getInflateOccupancy(cps_.points.col(j));

          if (!occ)
          {
            out_id = j;
            break;
          }
        }
        if (j >= cps_.size) // fail to get the obs free point
        {
          RCLCPP_WARN(rclcpp::get_logger("check_collision_and_rebound"), 
                      "WARN! terminal point of the current trajectory is in obstacle, skip this planning.");

          force_stop_type_ = STOP_FOR_ERROR;
          return false;
        }

        i = j + 1;

        segment_ids.push_back(std::pair<int, int>(in_id, out_id));
      }
    }

    if (flag_new_obs_valid)
    {
      vector<vector<Eigen::Vector3d>> a_star_pathes;
      for (size_t i = 0; i < segment_ids.size(); ++i)
      {
        /*** a star search ***/
        Eigen::Vector3d in(cps_.points.col(segment_ids[i].first)), out(cps_.points.col(segment_ids[i].second));
        if (a_star_->AstarSearch(/*(in-out).norm()/10+0.05*/ 0.1, in, out))
        {
          a_star_pathes.push_back(a_star_->getPath());
        }
        else
        {
          RCLCPP_ERROR(rclcpp::get_logger("check_collision_and_rebound"), "a star error");
          segment_ids.erase(segment_ids.begin() + i);
          i--;
        }
      }

      for (size_t i = 1; i < segment_ids.size(); i++) // Avoid overlap
      {
        if (segment_ids[i - 1].second >= segment_ids[i].first)
        {
          double middle = (double)(segment_ids[i - 1].second + segment_ids[i].first) / 2.0;
          segment_ids[i - 1].second = static_cast<int>(middle - 0.1);
          segment_ids[i].first = static_cast<int>(middle + 1.1);
        }
      }

      /*** Assign parameters to each segment ***/
      for (size_t i = 0; i < segment_ids.size(); ++i)
      {
        // step 1
        for (int j = segment_ids[i].first; j <= segment_ids[i].second; ++j)
          cps_.flag_temp[j] = false;

        // step 2
        int got_intersection_id = -1;
        for (int j = segment_ids[i].first + 1; j < segment_ids[i].second; ++j)
        {
          Eigen::Vector3d ctrl_pts_law(cps_.points.col(j + 1) - cps_.points.col(j - 1)), intersection_point;
          int Astar_id = a_star_pathes[i].size() / 2, last_Astar_id; // Let "Astar_id = id_of_the_most_far_away_Astar_point" will be better, but it needs more computation
          double val = (a_star_pathes[i][Astar_id] - cps_.points.col(j)).dot(ctrl_pts_law), last_val = val;
          while (Astar_id >= 0 && Astar_id < (int)a_star_pathes[i].size())
          {
            last_Astar_id = Astar_id;

            if (val >= 0)
              --Astar_id;
            else
              ++Astar_id;

            val = (a_star_pathes[i][Astar_id] - cps_.points.col(j)).dot(ctrl_pts_law);

            // cout << val << endl;

            if (val * last_val <= 0 && (abs(val) > 0 || abs(last_val) > 0)) // val = last_val = 0.0 is not allowed
            {
              intersection_point =
                  a_star_pathes[i][Astar_id] +
                  ((a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id]) *
                   (ctrl_pts_law.dot(cps_.points.col(j) - a_star_pathes[i][Astar_id]) / ctrl_pts_law.dot(a_star_pathes[i][Astar_id] - a_star_pathes[i][last_Astar_id])) // = t
                  );

              got_intersection_id = j;
              break;
            }
          }

          if (got_intersection_id >= 0)
          {
            double length = (intersection_point - cps_.points.col(j)).norm();
            if (length > 1e-5)
            {
              cps_.flag_temp[j] = true;
              for (double a = length; a >= 0.0; a -= grid_map_->getResolution())
              {
                bool occ = grid_map_->getInflateOccupancy((a / length) * intersection_point + (1 - a / length) * cps_.points.col(j));

                if (occ || a < grid_map_->getResolution())
                {
                  if (occ)
                    a += grid_map_->getResolution();
                  cps_.base_point[j].push_back((a / length) * intersection_point + (1 - a / length) * cps_.points.col(j));
                  cps_.direction[j].push_back((intersection_point - cps_.points.col(j)).normalized());
                  break;
                }
              }
            }
            else
            {
              got_intersection_id = -1;
            }
          }
        }

        // step 3
        if (got_intersection_id >= 0)
        {
          for (int j = got_intersection_id + 1; j <= segment_ids[i].second; ++j)
            if (!cps_.flag_temp[j])
            {
              cps_.base_point[j].push_back(cps_.base_point[j - 1].back());
              cps_.direction[j].push_back(cps_.direction[j - 1].back());
            }

          for (int j = got_intersection_id - 1; j >= segment_ids[i].first; --j)
            if (!cps_.flag_temp[j])
            {
              cps_.base_point[j].push_back(cps_.base_point[j + 1].back());
              cps_.direction[j].push_back(cps_.direction[j + 1].back());
            }
        }
        else
          RCLCPP_WARN(rclcpp::get_logger("check_collision_and_rebound"), "Failed to generate direction. It doesn't matter.");
      }

      force_stop_type_ = STOP_FOR_REBOUND;
      return true;
    }

    return false;
  }

  // 设置时间间隔ts，调用rebound_optimize(final_cost)将轨迹推出障碍物，得到最优的无碰撞轨迹，并将其控制点赋值给optimal_points
  bool BsplineOptimizer::BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double ts)
  {
    setBsplineInterval(ts);

    double final_cost;
    bool flag_success = rebound_optimize(final_cost);

    optimal_points = cps_.points;

    return flag_success;
  }

  // 设置初始控制点control_points、时间间隔ts，调用rebound_optimize(final_cost)将轨迹推出障碍物，
  // 得到最优的无碰撞轨迹，并将其控制点赋值给optimal_points
  bool BsplineOptimizer::BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double &final_cost, const ControlPoints &control_points, double ts)
  {
    // 将时间间隔存储到成员变量
    setBsplineInterval(ts);

    cps_ = control_points;

    bool flag_success = rebound_optimize(final_cost);

    optimal_points = cps_.points;

    return flag_success;
  }

  // 设置初始控制点init_points、时间间隔ts，调用refine_optimize()重新分配时间，得到最优的动力学可行轨迹，并将其控制点赋值给optimal_points
  bool BsplineOptimizer::BsplineOptimizeTrajRefine(const Eigen::MatrixXd &init_points, const double ts, Eigen::MatrixXd &optimal_points)
  {

    // 将控制点数据存储到成员变量
    setControlPoints(init_points);
    setBsplineInterval(ts);

    bool flag_success = refine_optimize();

    optimal_points = cps_.points;

    return flag_success;
  }

  // 使用L-BFGS方法对目标函数进行优化，得到光滑、无碰撞、动力学可行、与其他无人机碰撞、结束项的轨迹。
  bool BsplineOptimizer::rebound_optimize(double &final_cost)
  {
    if (use_neural_obstacle_oracle_ && !neural_obstacle_samples_.empty() && !neural_obstacle_constraints_ready_)
    {
      RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"),
                  "Neural-primary rebound optimize aborted: obstacle oracle constraints are unavailable.");
      return false;
    }

    iter_num_ = 0;
    int start_id = order_;
    // int end_id = this->cps_.size - order_; //Fixed end
    int end_id = this->cps_.size; // Free end
    // 变量个数
    variable_num_ = 3 * (end_id - start_id);

    rclcpp::Time t0 = rclcpp::Clock().now(), t1, t2;
    int restart_nums = 0, rebound_times = 0;
    ;
    bool flag_force_return, flag_occ, success;
    new_lambda2_ = lambda2_;
    constexpr int MAX_RESART_NUMS_SET = 3;
    const int max_restart_nums =
        use_neural_obstacle_oracle_ ? std::max(MAX_RESART_NUMS_SET, neural_oracle_max_restart_nums_)
                                    : MAX_RESART_NUMS_SET;
    do
    {
      /* ---------- prepare ---------- */
      min_cost_ = std::numeric_limits<double>::max();
      min_ellip_dist_ = INIT_min_ellip_dist_;
      iter_num_ = 0;
      flag_force_return = false;
      flag_occ = false;
      success = false;
      direct_neural_rebound_round_ = restart_nums;
      direct_neural_solver_retry_level_ = 0;

      // 控制点数组初始化
      double q[variable_num_];
      memcpy(q, cps_.points.data() + 3 * start_id, variable_num_ * sizeof(q[0]));

      // 初始化L-BFGS算法的参数
      lbfgs::lbfgs_parameter_t lbfgs_params;
      lbfgs::lbfgs_load_default_parameters(&lbfgs_params);
      lbfgs_params.mem_size = std::max(1, direct_neural_lbfgs_mem_size_); // 算法保存的历史优化步数
      lbfgs_params.max_iterations = 200;
      lbfgs_params.g_epsilon = std::max(0.0, direct_neural_lbfgs_g_epsilon_);
      lbfgs_params.f_dec_coeff = std::clamp(direct_neural_lbfgs_f_dec_coeff_, 1.0e-8, 0.499999);
      lbfgs_params.s_curv_coeff =
          std::clamp(direct_neural_lbfgs_curvature_coeff_, lbfgs_params.f_dec_coeff + 1.0e-6, 0.999999);
      lbfgs_params.max_linesearch = std::max(1, direct_neural_lbfgs_max_linesearch_);

      /* ---------- optimize ---------- */
      t1 = rclcpp::Clock().now();
      // 执行优化
      int result = lbfgs::lbfgs_optimize(variable_num_, q, &final_cost, BsplineOptimizer::costFunctionRebound, BsplineOptimizer::reboundStepBound, BsplineOptimizer::earlyExit, this, &lbfgs_params);
      t2 = rclcpp::Clock().now();
      double time_ms = (t2 - t1).seconds() * 1000;
      double total_time_ms = (t2 - t0).seconds() * 1000;

      /* ---------- success temporary, check collision again ---------- */
      // 收敛、达到最大迭代次数、已达到最小值或被停止，则进入碰撞检测阶段
      if (result == lbfgs::LBFGS_CONVERGENCE ||
          result == lbfgs::LBFGSERR_MAXIMUMITERATION ||
          result == lbfgs::LBFGS_ALREADY_MINIMIZED ||
          result == lbfgs::LBFGS_STOP)
      {
        // ROS_WARN("Solver error in planning!, return = %s", lbfgs::lbfgs_strerror(result));
        flag_force_return = false;

        /*** collision check, phase 1 ***/
        if ((min_ellip_dist_ != INIT_min_ellip_dist_) && (min_ellip_dist_ > swarm_clearance_))
        {
          success = false;
          restart_nums++;
          initControlPoints(cps_.points, false);
          new_lambda2_ *= 2; // 提高规避权重

          printf("\033[32miter(+1)=%d,time(ms)=%5.3f, swarm too close, keep optimizing\n\033[0m", iter_num_, time_ms);

          continue;
        }

        /*** collision check, phase 2 ***/
        if (use_neural_obstacle_oracle_)
        {
          std::vector<std::pair<int, int>> violating_segments;
          if (!assignNeuralObstacleConstraints(cps_.points, &violating_segments))
          {
            RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"),
                        "Neural-primary collision check lost obstacle constraints.");
            return false;
          }
          bool near_start_penetration = false;
          double violation_time = -1.0;
          double violation_signed_distance = std::numeric_limits<double>::quiet_NaN();
          double violation_required_clearance = std::numeric_limits<double>::quiet_NaN();
          int violation_local_cp = -1;
          int violation_sample_cp = -1;
          flag_occ = evaluateNeuralTrajectoryPenetration(cps_.points,
                                                         &near_start_penetration,
                                                         &violation_time,
                                                         &violation_signed_distance,
                                                         &violation_required_clearance,
                                                         &violation_local_cp,
                                                         &violation_sample_cp);
          if (near_start_penetration)
          {
            RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"),
                        "Neural-primary collision check reports penetration near the first control points. t=%.3f signed=%.3f required=%.3f local_cp=%d sample_cp=%d. Restarting with refreshed neural constraints.",
                        violation_time,
                        violation_signed_distance,
                        violation_required_clearance,
                        violation_local_cp,
                        violation_sample_cp);
            restart_nums++;
            initControlPoints(cps_.points, false);
            new_lambda2_ *= 2;
            if (restart_nums < max_restart_nums)
            {
              continue;
            }
            return false;
          }
        }
        else
        {
          // 创建均匀的B样条曲线
          UniformBspline traj = UniformBspline(cps_.points, 3, bspline_interval_);
          // 开始时间，结束时间
          double tm, tmp;
          traj.getTimeSpan(tm, tmp);
          // 计算时间步长
          double t_step = (tmp - tm) / ((traj.evaluateDeBoorT(tmp) - traj.evaluateDeBoorT(tm)).norm() / grid_map_->getResolution());
          // 遍历轨迹的前2/3部分进行障碍物检测
          for (double t = tm; t < tmp * 2 / 3; t += t_step) // Only check the closest 2/3 partition of the whole trajectory.
          {
            flag_occ = grid_map_->getInflateOccupancy(traj.evaluateDeBoorT(t));
            if (flag_occ)
            {
              // 如果在前三个控制点范围内检测到了碰撞则视为不可行
              if (t <= bspline_interval_) // First 3 control points in obstacles!
              {
                RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"), "First 3 control points in obstacles! return false, t=%f", t);
                return false;
              }

              break;
            }
          }
        }

        // cout << "XXXXXX" << ((cps_.points.col(cps_.points.cols()-1) + 4*cps_.points.col(cps_.points.cols()-2) + cps_.points.col(cps_.points.cols()-3))/6 - local_target_pt_).norm() << endl;

        /*** collision check, phase 3 ***/
// #define USE_SECOND_CLEARENCE_CHECK
#ifdef USE_SECOND_CLEARENCE_CHECK
        bool flag_cls_xyp, flag_cls_xyn, flag_cls_zp, flag_cls_zn;
        Eigen::Vector3d start_end_vec = traj.evaluateDeBoorT(tmp) - traj.evaluateDeBoorT(tm);
        Eigen::Vector3d offset_xy(-start_end_vec(0), start_end_vec(1), 0);
        offset_xy.normalize();
        Eigen::Vector3d offset_z = start_end_vec.cross(offset_xy);
        offset_z.normalize();
        offset_xy *= cps_.clearance / 2;
        offset_z *= cps_.clearance / 2;

        Eigen::MatrixXd check_pts(cps_.points.rows(), cps_.points.cols());
        for (Eigen::Index i = 0; i < cps_.points.cols(); i++)
        {
          check_pts.col(i) = cps_.points.col(i);
          check_pts(0, i) += offset_xy(0);
          check_pts(1, i) += offset_xy(1);
          check_pts(2, i) += offset_xy(2);
        }
        flag_cls_xyp = initControlPoints(check_pts, false).size() > 0;
        for (Eigen::Index i = 0; i < cps_.points.cols(); i++)
        {
          check_pts(0, i) -= 2 * offset_xy(0);
          check_pts(1, i) -= 2 * offset_xy(1);
          check_pts(2, i) -= 2 * offset_xy(2);
        }
        flag_cls_xyn = initControlPoints(check_pts, false).size() > 0;
        for (Eigen::Index i = 0; i < cps_.points.cols(); i++)
        {
          check_pts(0, i) += offset_xy(0) + offset_z(0);
          check_pts(1, i) += offset_xy(1) + offset_z(1);
          check_pts(2, i) += offset_xy(2) + offset_z(2);
        }
        flag_cls_zp = initControlPoints(check_pts, false).size() > 0;
        for (Eigen::Index i = 0; i < cps_.points.cols(); i++)
        {
          check_pts(0, i) -= 2 * offset_z(0);
          check_pts(1, i) -= 2 * offset_z(1);
          check_pts(2, i) -= 2 * offset_z(2);
        }
        flag_cls_zn = initControlPoints(check_pts, false).size() > 0;
        if ((flag_cls_xyp ^ flag_cls_xyn) || (flag_cls_zp ^ flag_cls_zn))
          flag_occ = true;
#endif

        // 如果没有检测到碰撞视为优化成功
        if (!flag_occ)
        {
          printf("\033[32miter(+1)=%d,time(ms)=%5.3f,total_t(ms)=%5.3f,cost=%5.3f\n\033[0m", iter_num_, time_ms, total_time_ms, final_cost);
          success = true;
        }
        // 如果有碰撞则重新初始化
        else // restart
        {
          restart_nums++;
          initControlPoints(cps_.points, false);
          new_lambda2_ *= 2;

          printf("\033[32miter(+1)=%d,time(ms)=%5.3f, collided, keep optimizing\n\033[0m", iter_num_, time_ms);
        }
      }
      // 如果优化被强制取消
      else if (result == lbfgs::LBFGSERR_CANCELED)
      {
        flag_force_return = true;
        rebound_times++;
        cout << "iter=" << iter_num_ << ",time(ms)=" << time_ms << ",rebound." << endl;
      }
      else
      {
        const bool retryable_solver_error =
            use_direct_neural_obstacle_term_ &&
            (result == lbfgs::LBFGSERR_ROUNDING_ERROR ||
             result == lbfgs::LBFGSERR_MAXIMUMLINESEARCH ||
             result == lbfgs::LBFGSERR_MINIMUMSTEP);
        if (retryable_solver_error &&
            direct_neural_solver_retry_level_ < std::max(0, direct_neural_solver_retry_attempts_))
        {
          ++direct_neural_solver_retry_level_;
          RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"),
                      "Solver error. Return = %d, %s. Retrying seed with reduced direct-neural activation retry=%d/%d retry_scale=%.3f.",
                      result,
                      lbfgs::lbfgs_strerror(result),
                      direct_neural_solver_retry_level_,
                      std::max(0, direct_neural_solver_retry_attempts_),
                      std::clamp(direct_neural_solver_retry_scale_, 0.0, 1.0));
          continue;
        }
        RCLCPP_WARN(rclcpp::get_logger("rebound_optimize"), 
                                        "Solver error. Return = %d, %s. Skip this planning.", result, lbfgs::lbfgs_strerror(result));
        // while (rclcpp::ok());
      }

    } while (
        ((flag_occ || ((min_ellip_dist_ != INIT_min_ellip_dist_) && (min_ellip_dist_ > swarm_clearance_))) && restart_nums < max_restart_nums) ||
        (flag_force_return && force_stop_type_ == STOP_FOR_REBOUND && rebound_times <= 20));

    return success;
  }

  // 使用L-BFGS方法对目标函数进行优化，得到重新分配时间后，光滑、拟合较好、动力学可行的轨迹。
  bool BsplineOptimizer::refine_optimize()
  {
    iter_num_ = 0;
    int start_id = order_;
    int end_id = this->cps_.points.cols() - order_;
    variable_num_ = 3 * (end_id - start_id);

    double q[variable_num_];
    double final_cost;

    memcpy(q, cps_.points.data() + 3 * start_id, variable_num_ * sizeof(q[0]));

    double origin_lambda4 = lambda4_;
    bool flag_safe = true;
    int iter_count = 0;
    do
    {
      lbfgs::lbfgs_parameter_t lbfgs_params;
      lbfgs::lbfgs_load_default_parameters(&lbfgs_params);
      lbfgs_params.mem_size = 16;
      lbfgs_params.max_iterations = 200;
      lbfgs_params.g_epsilon = 0.001;

      int result = lbfgs::lbfgs_optimize(variable_num_, q, &final_cost, BsplineOptimizer::costFunctionRefine, NULL, NULL, this, &lbfgs_params);
      if (result == lbfgs::LBFGS_CONVERGENCE ||
          result == lbfgs::LBFGSERR_MAXIMUMITERATION ||
          result == lbfgs::LBFGS_ALREADY_MINIMIZED ||
          result == lbfgs::LBFGS_STOP)
      {
        // pass
      }
      else
      {
        RCLCPP_ERROR(rclcpp::get_logger("refine_optimize"), 
                                        "Solver error in refining!, return = %d, %s", result, lbfgs::lbfgs_strerror(result));
      }

      // 使用优化后的控制点创建新的轨迹
      UniformBspline traj = UniformBspline(cps_.points, 3, bspline_interval_);
      double tm, tmp;
      traj.getTimeSpan(tm, tmp);
      double t_step = (tmp - tm) / ((traj.evaluateDeBoorT(tmp) - traj.evaluateDeBoorT(tm)).norm() / grid_map_->getResolution()); // Step size is defined as the maximum size that can passes throgth every gird.
      for (double t = tm; t < tmp * 2 / 3; t += t_step)
      {
        if (grid_map_->getInflateOccupancy(traj.evaluateDeBoorT(t)))
        {
          // cout << "Refined traj hit_obs, t=" << t << " P=" << traj.evaluateDeBoorT(t).transpose() << endl;

          // 将ref_pts存储为矩阵形式
          Eigen::MatrixXd ref_pts(ref_pts_.size(), 3);
          for (size_t i = 0; i < ref_pts_.size(); i++)
          {
            ref_pts.row(i) = ref_pts_[i].transpose();
          }

          flag_safe = false;
          break;
        }
      }

      // 如果存在碰撞则调整参数并重新迭代
      if (!flag_safe)
        lambda4_ *= 2;

      iter_count++;
    } while (!flag_safe && iter_count <= 0);

    lambda4_ = origin_lambda4;

    // cout << "iter_num_=" << iter_num_ << endl;

    return flag_safe;
  }

  // 计算损失
  void BsplineOptimizer::combineCostRebound(const double *x, double *grad, double &f_combine, const int n)
  {
    // cout << "drone_id_=" << drone_id_ << endl;
    // cout << "cps_.points.size()=" << cps_.points.size() << endl;
    // cout << "n=" << n << endl;
    // cout << "sizeof(x[0])=" << sizeof(x[0]) << endl;

    memcpy(cps_.points.data() + 3 * order_, x, n * sizeof(x[0]));

    /* ---------- evaluate cost and gradient ---------- */
    double f_smoothness, f_distance, f_neural_guidance, f_feasibility /*, f_mov_objs*/, f_swarm, f_terminal;

    Eigen::MatrixXd g_smoothness = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_distance = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_neural_guidance = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_feasibility = Eigen::MatrixXd::Zero(3, cps_.size);
    // Eigen::MatrixXd g_mov_objs = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_swarm = Eigen::MatrixXd::Zero(3, cps_.size);
    Eigen::MatrixXd g_terminal = Eigen::MatrixXd::Zero(3, cps_.size);

    calcSmoothnessCost(cps_.points, f_smoothness, g_smoothness);
    calcDistanceCostRebound(cps_.points, f_distance, g_distance, iter_num_, f_smoothness);
    calcNeuralGuidanceCost(cps_.points, f_neural_guidance, g_neural_guidance);
    calcFeasibilityCost(cps_.points, f_feasibility, g_feasibility);
    // calcMovingObjCost(cps_.points, f_mov_objs, g_mov_objs);
    calcSwarmCost(cps_.points, f_swarm, g_swarm);
    calcTerminalCost(cps_.points, f_terminal, g_terminal);

    double neural_weight = new_lambda2_ * lambda_neural_guidance_;
    f_combine = lambda1_ * f_smoothness + new_lambda2_ * f_distance + neural_weight * f_neural_guidance + lambda3_ * f_feasibility + new_lambda2_ * f_swarm + lambda2_ * f_terminal;
    // f_combine = lambda1_ * f_smoothness + new_lambda2_ * f_distance + lambda3_ * f_feasibility + new_lambda2_ * f_mov_objs;
    // printf("origin %f %f %f %f\n", f_smoothness, f_distance, f_feasibility, f_combine);

    Eigen::MatrixXd grad_3D = lambda1_ * g_smoothness + new_lambda2_ * g_distance + neural_weight * g_neural_guidance + lambda3_ * g_feasibility + new_lambda2_ * g_swarm + lambda2_ * g_terminal;
    // Eigen::MatrixXd grad_3D = lambda1_ * g_smoothness + new_lambda2_ * g_distance + lambda3_ * g_feasibility + new_lambda2_ * g_mov_objs;
    memcpy(grad, grad_3D.data() + 3 * order_, n * sizeof(grad[0]));
  }

  // 计算优化后的损失
  void BsplineOptimizer::combineCostRefine(const double *x, double *grad, double &f_combine, const int n)
  {

    memcpy(cps_.points.data() + 3 * order_, x, n * sizeof(x[0]));

    /* ---------- evaluate cost and gradient ---------- */
    double f_smoothness, f_fitness, f_feasibility;

    Eigen::MatrixXd g_smoothness = Eigen::MatrixXd::Zero(3, cps_.points.cols());
    Eigen::MatrixXd g_fitness = Eigen::MatrixXd::Zero(3, cps_.points.cols());
    Eigen::MatrixXd g_feasibility = Eigen::MatrixXd::Zero(3, cps_.points.cols());

    // time_satrt = rclcpp::Clock().now();

    calcSmoothnessCost(cps_.points, f_smoothness, g_smoothness);
    calcFitnessCost(cps_.points, f_fitness, g_fitness);
    calcFeasibilityCost(cps_.points, f_feasibility, g_feasibility);

    /* ---------- convert to solver format...---------- */
    f_combine = lambda1_ * f_smoothness + lambda4_ * f_fitness + lambda3_ * f_feasibility;
    // printf("origin %f %f %f %f\n", f_smoothness, f_fitness, f_feasibility, f_combine);

    Eigen::MatrixXd grad_3D = lambda1_ * g_smoothness + lambda4_ * g_fitness + lambda3_ * g_feasibility;
    memcpy(grad, grad_3D.data() + 3 * order_, n * sizeof(grad[0]));
  }

} // namespace ego_planner

// #include <fstream>
#include <ego_planner/planner_manager.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include "visualization_msgs/msg/marker.hpp" // zx-todo

namespace ego_planner
{

  EGOPlannerManager::EGOPlannerManager() {}

  EGOPlannerManager::~EGOPlannerManager() {}

  void EGOPlannerManager::initPlanModules(rclcpp::Node::SharedPtr &node, PlanningVisualization::Ptr vis)
  {
    node->declare_parameter("manager/max_vel", -1.0);
    node->declare_parameter("manager/max_acc", -1.0);
    node->declare_parameter("manager/max_jerk", -1.0);
    node->declare_parameter("manager/feasibility_tolerance", 0.0);
    node->declare_parameter("manager/control_points_distance", -1.0);
    node->declare_parameter("manager/planning_horizon", 5.0);
    node->declare_parameter("manager/use_distinctive_trajs", false);
    node->declare_parameter("manager/drone_id", -1);
    node->declare_parameter("manager/use_neural_seed_shaper", true);
    node->declare_parameter("manager/neural_seed_min_support", 0.5);
    node->declare_parameter("manager/neural_seed_shaping_iterations", 2);
    node->declare_parameter("manager/neural_seed_extra_margin", 0.08);
    node->declare_parameter("manager/neural_seed_influence_radius", 0.8);
    node->declare_parameter("manager/neural_seed_max_shift", 0.35);
    node->declare_parameter("manager/neural_seed_neighbor_spread", 0.35);
    node->declare_parameter("manager/neural_seed_detour_offset", 0.3);

    node->get_parameter("manager/max_vel", pp_.max_vel_);
    node->get_parameter("manager/max_acc", pp_.max_acc_);
    node->get_parameter("manager/max_jerk", pp_.max_jerk_);
    node->get_parameter("manager/feasibility_tolerance", pp_.feasibility_tolerance_);
    node->get_parameter("manager/control_points_distance", pp_.ctrl_pt_dist);
    node->get_parameter("manager/planning_horizon", pp_.planning_horizen_);
    node->get_parameter("manager/use_distinctive_trajs", pp_.use_distinctive_trajs);
    node->get_parameter("manager/drone_id", pp_.drone_id);
    node->get_parameter("manager/use_neural_seed_shaper", use_neural_seed_shaper_);
    node->get_parameter("manager/neural_seed_min_support", neural_seed_min_support_);
    node->get_parameter("manager/neural_seed_shaping_iterations", neural_seed_shaping_iterations_);
    node->get_parameter("manager/neural_seed_extra_margin", neural_seed_extra_margin_);
    node->get_parameter("manager/neural_seed_influence_radius", neural_seed_influence_radius_);
    node->get_parameter("manager/neural_seed_max_shift", neural_seed_max_shift_);
    node->get_parameter("manager/neural_seed_neighbor_spread", neural_seed_neighbor_spread_);
    node->get_parameter("manager/neural_seed_detour_offset", neural_seed_detour_offset_);

    local_data_.traj_id_ = 0;
    grid_map_.reset(new GridMap);
    // grid_map_->initMap(nh);
    grid_map_->initMap(node);

    bspline_optimizer_.reset(new BsplineOptimizer);
    // bspline_optimizer_->setParam(nh);
    bspline_optimizer_->setParam(node);
    bspline_optimizer_->setEnvironment(grid_map_, obj_predictor_);
    bspline_optimizer_->a_star_.reset(new AStar);
    bspline_optimizer_->a_star_->initGridMap(grid_map_, Eigen::Vector3i(100, 100, 100));

    visualization_ = vis;
  }

  void EGOPlannerManager::setNeuralObstacleSamples(const std::vector<Eigen::Vector3d> &query_points,
                                                   const std::vector<Eigen::Vector3d> &clearance_gradients,
                                                   const std::vector<double> &clearances,
                                                   const std::vector<double> &supports,
                                                   const std::vector<double> &penalties,
                                                   const std::vector<int> &control_point_indices,
                                                   double weight_scale)
  {
    neural_seed_samples_.clear();
    size_t sample_count = query_points.size();
    sample_count = std::min(sample_count, clearance_gradients.size());
    sample_count = std::min(sample_count, clearances.size());
    sample_count = std::min(sample_count, supports.size());
    neural_seed_samples_.reserve(sample_count);
    for (size_t i = 0; i < sample_count; ++i)
    {
      if (!query_points[i].allFinite() || !clearance_gradients[i].allFinite() ||
          !std::isfinite(clearances[i]) || !std::isfinite(supports[i]))
      {
        continue;
      }
      Eigen::Vector3d direction = clearance_gradients[i];
      const double norm = direction.norm();
      if (norm <= 1.0e-6)
      {
        continue;
      }
      direction /= norm;
      NeuralSeedSample sample;
      sample.query_point = query_points[i];
      sample.direction = direction;
      sample.clearance = clearances[i];
      sample.support = std::clamp(supports[i], 0.0, 1.0);
      sample.boundary_point = sample.query_point - sample.clearance * sample.direction;
      neural_seed_samples_.push_back(sample);
    }

    bspline_optimizer_->setNeuralObstacleSamples(
        query_points,
        clearance_gradients,
        clearances,
        supports,
        penalties,
        control_point_indices,
        weight_scale);
  }

  void EGOPlannerManager::setDirectNeuralContext(const std::vector<float> &latent,
                                                 const Eigen::Vector3d &world_position,
                                                 const Eigen::Quaterniond &world_orientation)
  {
    bspline_optimizer_->setDirectNeuralContext(latent, world_position, world_orientation);
  }

  void EGOPlannerManager::clearDirectNeuralContext()
  {
    bspline_optimizer_->clearDirectNeuralContext();
  }

  void EGOPlannerManager::clearNeuralObstacleSamples()
  {
    neural_seed_samples_.clear();
    bspline_optimizer_->clearNeuralObstacleSamples();
  }

  bool EGOPlannerManager::usingDirectNeuralObstacleTerm(void) const
  {
    return bspline_optimizer_ && bspline_optimizer_->usingDirectNeuralObstacleTerm();
  }

  bool EGOPlannerManager::evaluateClassicalFieldAtQueryPoint(const Eigen::Vector3d &query_point,
                                                             Eigen::Vector3d &clearance_gradient,
                                                             double &signed_clearance,
                                                             double &support) const
  {
    clearance_gradient = Eigen::Vector3d::Zero();
    signed_clearance = 0.0;
    support = 0.0;

    if (!grid_map_ || !query_point.allFinite() || !grid_map_->isInMap(query_point))
    {
      return false;
    }

    Eigen::Vector3i center_idx;
    grid_map_->posToIndex(query_point, center_idx);
    if (!grid_map_->isInMap(center_idx))
    {
      return false;
    }

    const bool query_in_occupied = grid_map_->getInflateOccupancy(query_point) == 1;
    const double resolution = grid_map_->getResolution();
    const double reference_clearance =
        bspline_optimizer_ ? std::max(0.2, bspline_optimizer_->getObstacleClearance()) : 0.2;
    const double search_radius = std::max(1.5, reference_clearance * 3.0);
    const int search_steps =
        std::max(1, static_cast<int>(std::ceil(search_radius / std::max(1.0e-3, resolution))));

    double best_sq_dist = std::numeric_limits<double>::infinity();
    Eigen::Vector3d best_reference = Eigen::Vector3d::Zero();
    bool found = false;
    for (int dx = -search_steps; dx <= search_steps; ++dx)
    {
      for (int dy = -search_steps; dy <= search_steps; ++dy)
      {
        for (int dz = -search_steps; dz <= search_steps; ++dz)
        {
          const Eigen::Vector3i idx = center_idx + Eigen::Vector3i(dx, dy, dz);
          if (!grid_map_->isInMap(idx))
          {
            continue;
          }

          const bool occupied = grid_map_->isKnownOccupied(idx);
          const bool free = grid_map_->isKnownFree(idx);
          if ((!query_in_occupied && !occupied) || (query_in_occupied && !free))
          {
            continue;
          }

          Eigen::Vector3d voxel_center;
          grid_map_->indexToPos(idx, voxel_center);
          const double sq_dist = (query_point - voxel_center).squaredNorm();
          if (sq_dist < best_sq_dist)
          {
            best_sq_dist = sq_dist;
            best_reference = voxel_center;
            found = true;
          }
        }
      }
    }

    if (!found)
    {
      if (!query_in_occupied)
      {
        signed_clearance = search_radius;
        support = 1.0;
        clearance_gradient = Eigen::Vector3d::Zero();
        return true;
      }
      return false;
    }

    clearance_gradient = query_in_occupied ? (best_reference - query_point) : (query_point - best_reference);
    const double gradient_norm = clearance_gradient.norm();
    if (!clearance_gradient.allFinite() || gradient_norm <= 1.0e-6)
    {
      clearance_gradient = Eigen::Vector3d::Zero();
      return false;
    }

    clearance_gradient /= gradient_norm;
    signed_clearance = std::sqrt(best_sq_dist);
    if (query_in_occupied)
    {
      signed_clearance = -signed_clearance;
    }
    support = 1.0;
    return true;
  }

  void EGOPlannerManager::evaluateClassicalFieldAtQueryPoints(const std::vector<Eigen::Vector3d> &query_points,
                                                              std::vector<Eigen::Vector3d> &clearance_gradients,
                                                              std::vector<double> &clearances,
                                                              std::vector<double> &supports) const
  {
    clearance_gradients.clear();
    clearances.clear();
    supports.clear();

    clearance_gradients.reserve(query_points.size());
    clearances.reserve(query_points.size());
    supports.reserve(query_points.size());

    for (const auto &query_point : query_points)
    {
      Eigen::Vector3d clearance_gradient = Eigen::Vector3d::Zero();
      double signed_clearance = 0.0;
      double support = 0.0;
      evaluateClassicalFieldAtQueryPoint(query_point, clearance_gradient, signed_clearance, support);
      clearance_gradients.push_back(clearance_gradient);
      clearances.push_back(signed_clearance);
      supports.push_back(std::clamp(support, 0.0, 1.0));
    }
  }

  void EGOPlannerManager::getClassicalFieldSamples(std::vector<Eigen::Vector3d> &query_points,
                                                   std::vector<Eigen::Vector3d> &clearance_gradients,
                                                   std::vector<double> &clearances,
                                                   std::vector<double> &penalties,
                                                   std::vector<int> &control_point_indices) const
  {
    query_points.clear();
    clearance_gradients.clear();
    clearances.clear();
    penalties.clear();
    control_point_indices.clear();

    if (!bspline_optimizer_)
    {
      return;
    }

    const ControlPoints cps = bspline_optimizer_->getControlPoints();
    const int order = bspline_optimizer_->getOrder();
    if (cps.size <= 0 || cps.points.cols() <= 0)
    {
      return;
    }

    if (!grid_map_)
    {
      return;
    }

    const int end_idx = cps.points.cols() - order;
    for (int i = order; i < end_idx; ++i)
    {
      const Eigen::Vector3d query_point = cps.points.col(i);
      Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
      double signed_clearance = 0.0;
      double support = 0.0;
      if (!evaluateClassicalFieldAtQueryPoint(query_point, gradient, signed_clearance, support) || support <= 0.0)
      {
        continue;
      }

      const double slack = std::max(0.0, cps.clearance - signed_clearance);
      const double penalty = slack * slack;
      query_points.push_back(query_point);
      clearance_gradients.push_back(gradient);
      clearances.push_back(signed_clearance);
      penalties.push_back(penalty);
      control_point_indices.push_back(i - order);
    }
  }

  bool EGOPlannerManager::shapePointSetWithNeuralSamples(std::vector<Eigen::Vector3d> &point_set,
                                                         const Eigen::Vector3d &start_pt,
                                                         const Eigen::Vector3d &target_pt,
                                                         const Eigen::Vector3d &detour_axis,
                                                         double detour_scale) const
  {
    if (!use_neural_seed_shaper_ ||
        !bspline_optimizer_ ||
        !bspline_optimizer_->usingNeuralObstacleOracle() ||
        neural_seed_samples_.empty() ||
        point_set.size() < 3)
    {
      return false;
    }

    Eigen::Vector3d forward = target_pt - start_pt;
    if (forward.norm() <= 1.0e-6 && point_set.size() >= 2)
    {
      forward = point_set.back() - point_set.front();
    }
    if (forward.norm() <= 1.0e-6)
    {
      return false;
    }
    forward.normalize();

    Eigen::Vector3d detour_dir = detour_axis;
    if (detour_dir.norm() > 1.0e-6)
    {
      detour_dir.normalize();
    }

    const double support_threshold = std::clamp(neural_seed_min_support_, 0.0, 1.0);
    const double safe_margin =
        std::max(0.05, bspline_optimizer_->getObstacleClearance() + std::max(0.0, neural_seed_extra_margin_));
    const double influence_radius =
        std::max(std::max(pp_.ctrl_pt_dist * 1.5, 0.35), neural_seed_influence_radius_);
    const double max_shift = std::max(0.05, neural_seed_max_shift_);
    const double neighbor_spread = std::clamp(neural_seed_neighbor_spread_, 0.0, 1.0);
    const int iterations = std::max(1, neural_seed_shaping_iterations_);

    bool applied_any_shift = false;
    for (int iter = 0; iter < iterations; ++iter)
    {
      std::vector<Eigen::Vector3d> accumulated_shift(point_set.size(), Eigen::Vector3d::Zero());
      std::vector<int> hit_count(point_set.size(), 0);
      bool have_active_deficit = false;

      for (size_t i = 1; i + 1 < point_set.size(); ++i)
      {
        const Eigen::Vector3d &point = point_set[i];
        Eigen::Vector3d obstacle_shift = Eigen::Vector3d::Zero();
        double obstacle_weight = 0.0;
        double frontal_pressure = 0.0;

        for (const auto &sample : neural_seed_samples_)
        {
          if (sample.support < support_threshold)
          {
            continue;
          }
          const double query_distance = (point - sample.query_point).norm();
          if (query_distance > influence_radius)
          {
            continue;
          }

          const double signed_distance = (point - sample.boundary_point).dot(sample.direction);
          const double deficit = safe_margin - signed_distance;
          if (deficit <= 0.0)
          {
            continue;
          }

          have_active_deficit = true;
          const double weight =
              (1.0 - query_distance / influence_radius) * (0.35 + 0.65 * std::clamp(sample.support, 0.0, 1.0));
          obstacle_shift += weight * deficit * sample.direction;
          obstacle_weight += weight;
          frontal_pressure += weight * deficit * std::max(0.0, -sample.direction.dot(forward));
        }

        if (obstacle_weight <= 1.0e-6)
        {
          continue;
        }

        Eigen::Vector3d shift = obstacle_shift / obstacle_weight;
        const double path_alpha =
            point_set.size() > 1 ? static_cast<double>(i) / static_cast<double>(point_set.size() - 1) : 0.0;
        const double corridor_gain = 0.55 + 0.45 * std::exp(-1.8 * path_alpha);
        if (detour_dir.norm() > 1.0e-6 && frontal_pressure > 1.0e-6 && detour_scale > 1.0e-6)
        {
          const double detour_gain = std::min(detour_scale, 0.65 * frontal_pressure);
          shift += corridor_gain * detour_gain * detour_dir;
        }

        const double point_max_shift = max_shift * (i <= 2 ? 1.35 : 1.0);
        const double shift_norm = shift.norm();
        if (shift_norm > point_max_shift)
        {
          shift *= point_max_shift / shift_norm;
        }
        if (!shift.allFinite() || shift.norm() <= 1.0e-6)
        {
          continue;
        }

        accumulated_shift[i] += shift;
        hit_count[i] += 1;
        if (neighbor_spread > 1.0e-6)
        {
          if (i > 1)
          {
            accumulated_shift[i - 1] += neighbor_spread * shift;
            hit_count[i - 1] += 1;
          }
          if (i + 1 < point_set.size() - 1)
          {
            accumulated_shift[i + 1] += neighbor_spread * shift;
            hit_count[i + 1] += 1;
          }
        }
      }

      if (!have_active_deficit)
      {
        break;
      }

      bool shifted_this_iter = false;
      for (size_t i = 1; i + 1 < point_set.size(); ++i)
      {
        if (hit_count[i] <= 0)
        {
          continue;
        }
        point_set[i] += accumulated_shift[i] / static_cast<double>(hit_count[i]);
        shifted_this_iter = true;
        applied_any_shift = true;
      }
      if (!shifted_this_iter)
      {
        break;
      }
    }

    return applied_any_shift;
  }

  bool EGOPlannerManager::injectNeuralLaunchPrefix(std::vector<Eigen::Vector3d> &point_set,
                                                   const Eigen::Vector3d &start_pt,
                                                   const Eigen::Vector3d &target_pt,
                                                   const Eigen::Vector3d &detour_axis,
                                                   double detour_scale) const
  {
    if (!use_neural_seed_shaper_ ||
        detour_axis.norm() <= 1.0e-6 ||
        detour_scale <= 1.0e-6 ||
        point_set.size() < 2)
    {
      return false;
    }

    Eigen::Vector3d forward = target_pt - start_pt;
    if (forward.norm() <= 1.0e-6)
    {
      forward = point_set.back() - point_set.front();
    }
    if (forward.norm() <= 1.0e-6)
    {
      return false;
    }
    forward.normalize();

    Eigen::Vector3d detour_dir = detour_axis.normalized();
    const double corridor_length = (target_pt - start_pt).norm();
    const double launch_spacing =
        std::min(std::max(0.15, 0.65 * pp_.ctrl_pt_dist), std::max(0.2, 0.3 * corridor_length));
    const double launch_offset =
        std::max(0.12, std::min(std::max(0.0, detour_scale), 1.1 * pp_.ctrl_pt_dist));

    Eigen::Vector3d anchor1 = start_pt + launch_spacing * forward + launch_offset * detour_dir;
    Eigen::Vector3d anchor2 = start_pt + 2.0 * launch_spacing * forward + 0.75 * launch_offset * detour_dir;

    std::vector<Eigen::Vector3d> new_point_set;
    new_point_set.reserve(point_set.size() + 2);
    new_point_set.push_back(point_set.front());
    new_point_set.push_back(anchor1);
    new_point_set.push_back(anchor2);

    for (size_t i = 1; i < point_set.size(); ++i)
    {
      const Eigen::Vector3d &point = point_set[i];
      if ((point - new_point_set.back()).norm() < 0.08)
      {
        continue;
      }
      new_point_set.push_back(point);
    }

    if (new_point_set.size() <= point_set.size())
    {
      return false;
    }

    point_set.swap(new_point_set);
    return true;
  }

  void EGOPlannerManager::buildNeuralSeedCandidates(const std::vector<Eigen::Vector3d> &base_point_set,
                                                    const Eigen::Vector3d &start_pt,
                                                    const Eigen::Vector3d &target_pt,
                                                    std::vector<std::vector<Eigen::Vector3d>> &seed_candidates) const
  {
    seed_candidates.clear();
    if (base_point_set.empty())
    {
      return;
    }

    auto append_candidate = [&](const std::vector<Eigen::Vector3d> &candidate)
    {
      if (candidate.empty())
      {
        return;
      }
      for (const auto &existing : seed_candidates)
      {
        if (existing.size() != candidate.size())
        {
          continue;
        }
        double max_point_delta = 0.0;
        for (size_t i = 0; i < candidate.size(); ++i)
        {
          max_point_delta = std::max(max_point_delta, (existing[i] - candidate[i]).norm());
        }
        if (max_point_delta < 0.05)
        {
          return;
        }
      }
      seed_candidates.push_back(candidate);
    };

    std::vector<Eigen::Vector3d> primary_seed = base_point_set;
    shapePointSetWithNeuralSamples(primary_seed, start_pt, target_pt);
    append_candidate(primary_seed);

    if (!use_neural_seed_shaper_ ||
        !bspline_optimizer_ ||
        !bspline_optimizer_->usingNeuralObstacleOracle() ||
        neural_seed_samples_.empty())
    {
      return;
    }

    Eigen::Vector3d forward = target_pt - start_pt;
    if (forward.norm() <= 1.0e-6)
    {
      forward = base_point_set.back() - base_point_set.front();
    }
    if (forward.norm() <= 1.0e-6)
    {
      return;
    }
    forward.normalize();

    Eigen::Vector3d lateral = forward.cross(Eigen::Vector3d::UnitZ());
    if (lateral.norm() <= 1.0e-6)
    {
      lateral = forward.unitOrthogonal();
    }
    else
    {
      lateral.normalize();
    }

    if (lateral.norm() <= 1.0e-6)
    {
      return;
    }

    for (double sign : {1.0, -1.0})
    {
      std::vector<Eigen::Vector3d> detour_seed = base_point_set;
      const Eigen::Vector3d detour_axis = sign * lateral;
      const double detour_scale = std::max(0.0, neural_seed_detour_offset_);
      const bool shaped = shapePointSetWithNeuralSamples(
          detour_seed,
          start_pt,
          target_pt,
          detour_axis,
          detour_scale);
      const bool prefixed =
          injectNeuralLaunchPrefix(detour_seed, start_pt, target_pt, detour_axis, detour_scale);
      if (shaped || prefixed)
      {
        append_candidate(detour_seed);
      }
    }
  }

  bool EGOPlannerManager::reboundReplan(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel,
                                        Eigen::Vector3d start_acc, Eigen::Vector3d local_target_pt,
                                        Eigen::Vector3d local_target_vel, bool flag_polyInit, bool flag_randomPolyTraj)
  {
    static int count = 0;
    printf("\033[47;30m\n[drone %d replan %d]==============================================\033[0m\n", pp_.drone_id, count++);

    if ((start_pt - local_target_pt).norm() < 0.2)
    {
      cout << "Close to goal" << endl;
      continous_failures_count_++;
      return false;
    }

    bspline_optimizer_->setLocalTargetPt(local_target_pt);

    rclcpp::Time t_start = rclcpp::Clock().now();
    rclcpp::Duration t_init(0, 0), t_opt(0, 0), t_refine(0, 0);

    /*** STEP 1: INIT
    根据起始点和目标点的距离计算首个时间步长ts,向量的模大于0.1则用1.5倍否则用5倍
    ***/
    double ts = (start_pt - local_target_pt).norm() > 0.1 ? pp_.ctrl_pt_dist / pp_.max_vel_ * 1.5 : pp_.ctrl_pt_dist / pp_.max_vel_ * 5; // pp_.ctrl_pt_dist / pp_.max_vel_ is too tense, and will surely exceed the acc/vel limits
    vector<Eigen::Vector3d> point_set, start_end_derivatives;
    static bool flag_first_call = true, flag_force_polynomial = false;
    bool flag_regenerate = false;
    do
    {
      point_set.clear();
      start_end_derivatives.clear();
      flag_regenerate = false;

      // 这里如果正常进入if（通常为初次生成），则do部分只进行一次，即只清空一次点集；若进入else则有可能对异常情况重置flag_regenerate并再do一次
      if (flag_first_call || flag_polyInit || flag_force_polynomial /*|| ( start_pt - local_target_pt ).norm() < 1.0*/) // Initial path generated from a min-snap traj by order.
      {
        flag_first_call = false;
        flag_force_polynomial = false;
        // 用于存储生成的轨迹
        PolynomialTraj gl_traj;

        double dist = (start_pt - local_target_pt).norm();
        // 判断 速度的平方/加速度 是否大于dist，并决定如何计算时间
        double time = pow(pp_.max_vel_, 2) / pp_.max_acc_ > dist ? sqrt(dist / pp_.max_acc_) : (dist - pow(pp_.max_vel_, 2) / pp_.max_acc_) / pp_.max_vel_ + 2 * pp_.max_vel_ / pp_.max_acc_;

        if (!flag_randomPolyTraj)
        // false生成一段单一的多项式轨迹，true生成一个包含随机插入点的轨迹
        {
          gl_traj = PolynomialTraj::one_segment_traj_gen(start_pt, start_vel, start_acc, local_target_pt, local_target_vel, Eigen::Vector3d::Zero(), time);
        }
        else
        {
          Eigen::Vector3d horizen_dir = ((start_pt - local_target_pt).cross(Eigen::Vector3d(0, 0, 1))).normalized();
          Eigen::Vector3d vertical_dir = ((start_pt - local_target_pt).cross(horizen_dir)).normalized();
          Eigen::Vector3d random_inserted_pt = (start_pt + local_target_pt) / 2 +
                                               (((double)rand()) / RAND_MAX - 0.5) * (start_pt - local_target_pt).norm() * horizen_dir * 0.8 * (-0.978 / (continous_failures_count_ + 0.989) + 0.989) +
                                               (((double)rand()) / RAND_MAX - 0.5) * (start_pt - local_target_pt).norm() * vertical_dir * 0.4 * (-0.978 / (continous_failures_count_ + 0.989) + 0.989);
          Eigen::MatrixXd pos(3, 3);
          pos.col(0) = start_pt;
          pos.col(1) = random_inserted_pt;
          pos.col(2) = local_target_pt;
          Eigen::VectorXd t(2);
          t(0) = t(1) = time / 2;
          gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, local_target_vel, start_acc, Eigen::Vector3d::Zero(), t);
        }

        double t;
        bool flag_too_far;
        ts *= 1.5; // ts will be divided by 1.5 in the next
        do
        {
          ts /= 1.5;
          point_set.clear();
          flag_too_far = false;
          Eigen::Vector3d last_pt = gl_traj.evaluate(0);
          for (t = 0; t < time; t += ts)
          {
            Eigen::Vector3d pt = gl_traj.evaluate(t);
            if ((last_pt - pt).norm() > pp_.ctrl_pt_dist * 1.5)
            {
              flag_too_far = true;
              break;
            }
            last_pt = pt;
            point_set.push_back(pt);
          }
        } while (flag_too_far || point_set.size() < 7); // To make sure the initial path has enough points.
        t -= ts;
        start_end_derivatives.push_back(gl_traj.evaluateVel(0));
        start_end_derivatives.push_back(local_target_vel);
        start_end_derivatives.push_back(gl_traj.evaluateAcc(0));
        start_end_derivatives.push_back(gl_traj.evaluateAcc(t));
      }
      else // Initial path generated from previous trajectory.
      {

        double t;
        double t_cur = (rclcpp::Clock().now() - local_data_.start_time_).seconds();

        vector<double> pseudo_arc_length;
        vector<Eigen::Vector3d> segment_point;
        pseudo_arc_length.push_back(0.0);
        for (t = t_cur; t < local_data_.duration_ + 1e-3; t += ts)
        {
          segment_point.push_back(local_data_.position_traj_.evaluateDeBoorT(t));
          if (t > t_cur)
          {
            pseudo_arc_length.push_back((segment_point.back() - segment_point[segment_point.size() - 2]).norm() + pseudo_arc_length.back());
          }
        }
        t -= ts;

        double poly_time = (local_data_.position_traj_.evaluateDeBoorT(t) - local_target_pt).norm() / pp_.max_vel_ * 2;
        if (poly_time > ts)
        {
          PolynomialTraj gl_traj = PolynomialTraj::one_segment_traj_gen(local_data_.position_traj_.evaluateDeBoorT(t),
                                                                        local_data_.velocity_traj_.evaluateDeBoorT(t),
                                                                        local_data_.acceleration_traj_.evaluateDeBoorT(t),
                                                                        local_target_pt, local_target_vel, Eigen::Vector3d::Zero(), poly_time);

          for (t = ts; t < poly_time; t += ts)
          {
            if (!pseudo_arc_length.empty())
            {
              segment_point.push_back(gl_traj.evaluate(t));
              pseudo_arc_length.push_back((segment_point.back() - segment_point[segment_point.size() - 2]).norm() + pseudo_arc_length.back());
            }
            else
            {
              RCLCPP_ERROR(rclcpp::get_logger("ego_planner"), "pseudo_arc_length is empty, return!");
              continous_failures_count_++;
              return false;
            }
          }
        }

        double sample_length = 0;
        double cps_dist = pp_.ctrl_pt_dist * 1.5; // cps_dist will be divided by 1.5 in the next
        size_t id = 0;
        do
        {
          cps_dist /= 1.5;
          point_set.clear();
          sample_length = 0;
          id = 0;
          while ((id <= pseudo_arc_length.size() - 2) && sample_length <= pseudo_arc_length.back())
          {
            if (sample_length >= pseudo_arc_length[id] && sample_length < pseudo_arc_length[id + 1])
            {
              point_set.push_back((sample_length - pseudo_arc_length[id]) / (pseudo_arc_length[id + 1] - pseudo_arc_length[id]) * segment_point[id + 1] +
                                  (pseudo_arc_length[id + 1] - sample_length) / (pseudo_arc_length[id + 1] - pseudo_arc_length[id]) * segment_point[id]);
              sample_length += cps_dist;
            }
            else
              id++;
          }
          point_set.push_back(local_target_pt);
        } while (point_set.size() < 7); // If the start point is very close to end point, this will help

        start_end_derivatives.push_back(local_data_.velocity_traj_.evaluateDeBoorT(t_cur));
        start_end_derivatives.push_back(local_target_vel);
        start_end_derivatives.push_back(local_data_.acceleration_traj_.evaluateDeBoorT(t_cur));
        start_end_derivatives.push_back(Eigen::Vector3d::Zero());

        if (point_set.size() > pp_.planning_horizen_ / pp_.ctrl_pt_dist * 3) // The initial path is unnormally too long!
        {
          flag_force_polynomial = true;
          flag_regenerate = true;
        }
      }
    } while (flag_regenerate);

    std::vector<std::vector<Eigen::Vector3d>> seed_candidates;
    buildNeuralSeedCandidates(point_set, start_pt, local_target_pt, seed_candidates);
    if (seed_candidates.empty())
    {
      seed_candidates.push_back(point_set);
    }
    RCLCPP_INFO(rclcpp::get_logger("ego_planner"),
                "reboundReplan prepared %zu seed candidates for this neural-primary attempt.",
                seed_candidates.size());

    Eigen::MatrixXd ctrl_pts;
    vector<std::pair<int, int>> segments;
    bool flag_step_1_success = false;
    vector<vector<Eigen::Vector3d>> vis_trajs;
    size_t selected_seed_idx = 0;
    t_init = rclcpp::Duration(0, 0);
    t_opt = rclcpp::Duration(0, 0);

    for (size_t candidate_idx = 0; candidate_idx < seed_candidates.size() && !flag_step_1_success; ++candidate_idx)
    {
      const auto &candidate_point_set = seed_candidates[candidate_idx];
      auto init_begin = rclcpp::Clock().now();

      Eigen::MatrixXd candidate_ctrl_pts;
      std::vector<Eigen::Vector3d> candidate_derivatives = start_end_derivatives;
      if (candidate_idx > 0 && candidate_point_set.size() >= 3)
      {
        Eigen::Vector3d launch_dir = candidate_point_set[1] - candidate_point_set[0];
        if (launch_dir.norm() > 1.0e-6)
        {
          launch_dir.normalize();
          const double start_speed =
              std::clamp(std::max(start_vel.norm(), 0.35 * pp_.max_vel_), 0.2, pp_.max_vel_);
          Eigen::Vector3d detour_start_vel = start_speed * launch_dir;
          candidate_derivatives[0] = 0.35 * start_vel + 0.65 * detour_start_vel;

          Eigen::Vector3d detour_start_acc =
              2.0 * (candidate_derivatives[0] - start_vel) / std::max(1.0e-3, ts);
          const double acc_norm = detour_start_acc.norm();
          if (acc_norm > pp_.max_acc_ && acc_norm > 1.0e-6)
          {
            detour_start_acc *= pp_.max_acc_ / acc_norm;
          }
          candidate_derivatives[2] = 0.5 * start_acc + 0.5 * detour_start_acc;
        }
      }

      UniformBspline::parameterizeToBspline(ts, candidate_point_set, candidate_derivatives, candidate_ctrl_pts);
      RCLCPP_INFO(rclcpp::get_logger("ego_planner"),
                  "reboundReplan seed[%zu/%zu] parameterized %ld control points. poly_init=%d random=%d",
                  candidate_idx + 1,
                  seed_candidates.size(),
                  static_cast<long>(candidate_ctrl_pts.cols()),
                  flag_polyInit,
                  flag_randomPolyTraj);

      std::vector<std::pair<int, int>> candidate_segments =
          bspline_optimizer_->initControlPoints(candidate_ctrl_pts, true);
      RCLCPP_INFO(rclcpp::get_logger("ego_planner"),
                  "reboundReplan seed[%zu/%zu] initControlPoints finished. segment_count=%zu",
                  candidate_idx + 1,
                  seed_candidates.size(),
                  candidate_segments.size());
      t_init = t_init + (rclcpp::Clock().now() - init_begin);

      auto opt_begin = rclcpp::Clock().now();
      bool candidate_success = false;
      std::vector<std::vector<Eigen::Vector3d>> candidate_vis_trajs;
      if (pp_.use_distinctive_trajs)
      {
        std::vector<ControlPoints> trajs = bspline_optimizer_->distinctiveTrajs(candidate_segments);
        cout << "\033[1;33m"
             << "seed[" << candidate_idx + 1 << "] multi-trajs=" << trajs.size() << "\033[1;0m" << endl;

        double final_cost, min_cost = 999999.0;
        Eigen::MatrixXd candidate_ctrl_pts_temp;
        for (int i = trajs.size() - 1; i >= 0; i--)
        {
          if (bspline_optimizer_->BsplineOptimizeTrajRebound(candidate_ctrl_pts_temp, final_cost, trajs[i], ts))
          {
            cout << "seed[" << candidate_idx + 1 << "] traj " << trajs.size() - i << " success." << endl;
            candidate_success = true;
            if (final_cost < min_cost)
            {
              min_cost = final_cost;
              candidate_ctrl_pts = candidate_ctrl_pts_temp;
            }

            std::vector<Eigen::Vector3d> vis_points;
            vis_points.reserve(candidate_ctrl_pts_temp.cols());
            for (int j = 0; j < candidate_ctrl_pts_temp.cols(); j++)
            {
              vis_points.push_back(candidate_ctrl_pts_temp.col(j));
            }
            candidate_vis_trajs.push_back(vis_points);
          }
          else
          {
            cout << "seed[" << candidate_idx + 1 << "] traj " << trajs.size() - i << " failed." << endl;
          }
        }
      }
      else
      {
        candidate_success = bspline_optimizer_->BsplineOptimizeTrajRebound(candidate_ctrl_pts, ts);
        visualization_->displayInitPathList(candidate_point_set, 0.2, 0);
      }
      t_opt = t_opt + (rclcpp::Clock().now() - opt_begin);

      if (candidate_success)
      {
        flag_step_1_success = true;
        selected_seed_idx = candidate_idx;
        point_set = candidate_point_set;
        ctrl_pts = candidate_ctrl_pts;
        segments = candidate_segments;
        vis_trajs = candidate_vis_trajs;
      }
      else
      {
        RCLCPP_WARN(rclcpp::get_logger("ego_planner"),
                    "reboundReplan seed[%zu/%zu] failed, trying next neural-aware seed if available.",
                    candidate_idx + 1,
                    seed_candidates.size());
      }
    }

    if (pp_.use_distinctive_trajs)
    {
      visualization_->displayMultiInitPathList(vis_trajs, 0.2);
    }

    cout << "plan_success=" << flag_step_1_success << endl;
    if (!flag_step_1_success)
    {
      visualization_->displayOptimalList(ctrl_pts, 0);
      continous_failures_count_++;
      return false;
    }

    if (seed_candidates.size() > 1)
    {
      RCLCPP_INFO(rclcpp::get_logger("ego_planner"),
                  "reboundReplan accepted neural-aware seed[%zu/%zu].",
                  selected_seed_idx + 1,
                  seed_candidates.size());
    }

    t_start = rclcpp::Clock().now();

    UniformBspline pos = UniformBspline(ctrl_pts, 3, ts);
    pos.setPhysicalLimits(pp_.max_vel_, pp_.max_acc_, pp_.feasibility_tolerance_);

    /*** STEP 3: REFINE(RE-ALLOCATE TIME) IF NECESSARY ***/
    // Note: Only adjust time in single drone mode. But we still allow drone_0 to adjust its time profile.
    if (pp_.drone_id <= 0)
    {

      double ratio;
      bool flag_step_2_success = true;
      if (!pos.checkFeasibility(ratio, false))
      {
        cout << "Need to reallocate time." << endl;

        Eigen::MatrixXd optimal_control_points;
        flag_step_2_success = refineTrajAlgo(pos, start_end_derivatives, ratio, ts, optimal_control_points);
        if (flag_step_2_success)
          pos = UniformBspline(optimal_control_points, 3, ts);
      }

      if (!flag_step_2_success)
      {
        printf("\033[34mThis refined trajectory hits obstacles. It doesn't matter if appeares occasionally. But if continously appearing, Increase parameter \"lambda_fitness\".\n\033[0m");
        continous_failures_count_++;
        return false;
      }
    }
    else
    {
      static bool print_once = true;
      if (print_once)
      {
        print_once = false;
        RCLCPP_ERROR(rclcpp::get_logger("ego_planner"), "IN SWARM MODE, REFINE DISABLED!");
      }
    }

    // t_refine = ros::Time::now() - t_start;
    t_refine = rclcpp::Clock().now() - t_start;

    // save planned results
    updateTrajInfo(pos, rclcpp::Clock().now());

    static double sum_time = 0;
    static int count_success = 0;

    sum_time += (t_init + t_opt + t_refine).seconds();

    count_success++;

    // cout << "total time:\033[42m" << (t_init + t_opt + t_refine).toSec() << "\033[0m,optimize:" << (t_init + t_opt).toSec() << ",refine:" << t_refine.toSec() << ",avg_time=" << sum_time / count_success << endl;
    cout << "total time:\033[42m" << (t_init + t_opt + t_refine).seconds() << "\033[0m,optimize:" << (t_init + t_opt).seconds() << ",refine:" << t_refine.seconds() << ",avg_time=" << sum_time / count_success << endl;

    // success. YoY
    continous_failures_count_ = 0;
    return true;
  }

  bool EGOPlannerManager::EmergencyStop(Eigen::Vector3d stop_pos)
  {
    Eigen::MatrixXd control_points(3, 6);
    for (int i = 0; i < 6; i++)
    {
      control_points.col(i) = stop_pos;
    }

    updateTrajInfo(UniformBspline(control_points, 3, 1.0), rclcpp::Clock().now());

    return true;
  }

  bool EGOPlannerManager::checkCollision(int drone_id)
  {
    // if (local_data_.start_time_.toSec() < 1e9) // It means my first planning has not started
    if (local_data_.start_time_.seconds() < 1e9)
      return false;

    // double my_traj_start_time = local_data_.start_time_.toSec();
    // double other_traj_start_time = swarm_trajs_buf_[drone_id].start_time_.toSec();
    double my_traj_start_time = local_data_.start_time_.seconds();
    double other_traj_start_time = swarm_trajs_buf_[drone_id].start_time_.seconds();

    double t_start = max(my_traj_start_time, other_traj_start_time);
    double t_end = min(my_traj_start_time + local_data_.duration_ * 2 / 3, other_traj_start_time + swarm_trajs_buf_[drone_id].duration_);

    for (double t = t_start; t < t_end; t += 0.03)
    {
      if ((local_data_.position_traj_.evaluateDeBoorT(t - my_traj_start_time) - swarm_trajs_buf_[drone_id].position_traj_.evaluateDeBoorT(t - other_traj_start_time)).norm() < bspline_optimizer_->getSwarmClearance())
      {
        return true;
      }
    }

    return false;
  }

  bool EGOPlannerManager::planGlobalTrajWaypoints(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                                                  const std::vector<Eigen::Vector3d> &waypoints, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc)
  {

    // generate global reference trajectory

    vector<Eigen::Vector3d> points;
    points.push_back(start_pos);

    for (size_t wp_i = 0; wp_i < waypoints.size(); wp_i++)
    {
      points.push_back(waypoints[wp_i]);
    }

    double total_len = 0;
    total_len += (start_pos - waypoints[0]).norm();
    for (size_t i = 0; i < waypoints.size() - 1; i++)
    {
      total_len += (waypoints[i + 1] - waypoints[i]).norm();
    }

    // insert intermediate points if too far
    vector<Eigen::Vector3d> inter_points;
    double dist_thresh = max(total_len / 8, 4.0);

    for (size_t i = 0; i < points.size() - 1; ++i)
    {
      inter_points.push_back(points.at(i));
      double dist = (points.at(i + 1) - points.at(i)).norm();

      if (dist > dist_thresh)
      {
        int id_num = floor(dist / dist_thresh) + 1;

        for (int j = 1; j < id_num; ++j)
        {
          Eigen::Vector3d inter_pt =
              points.at(i) * (1.0 - double(j) / id_num) + points.at(i + 1) * double(j) / id_num;
          inter_points.push_back(inter_pt);
        }
      }
    }

    inter_points.push_back(points.back());

    int pt_num = inter_points.size();
    Eigen::MatrixXd pos(3, pt_num);
    for (int i = 0; i < pt_num; ++i)
      pos.col(i) = inter_points[i];

    Eigen::Vector3d zero(0, 0, 0);
    Eigen::VectorXd time(pt_num - 1);
    for (int i = 0; i < pt_num - 1; ++i)
    {
      time(i) = (pos.col(i + 1) - pos.col(i)).norm() / (pp_.max_vel_);
    }

    time(0) *= 2.0;
    time(time.rows() - 1) *= 2.0;

    PolynomialTraj gl_traj;
    if (pos.cols() >= 3)
      gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, end_vel, start_acc, end_acc, time);
    else if (pos.cols() == 2)
      gl_traj = PolynomialTraj::one_segment_traj_gen(start_pos, start_vel, start_acc, pos.col(1), end_vel, end_acc, time(0));
    else
      return false;

    auto time_now = rclcpp::Clock().now();

    global_data_.setGlobalTraj(gl_traj, time_now);

    return true;
  }

  bool EGOPlannerManager::planGlobalTraj(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                                         const Eigen::Vector3d &end_pos, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc)
  {

    // generate global reference trajectory

    vector<Eigen::Vector3d> points;
    points.push_back(start_pos);
    points.push_back(end_pos);

    // insert intermediate points if too far
    vector<Eigen::Vector3d> inter_points;
    const double dist_thresh = 4.0;

    for (size_t i = 0; i < points.size() - 1; ++i)
    /*挨个读取点并计算点距判断是否需要插点，随后计算插点并写入矩阵，最后根据插点数量生成全局轨迹
      最终返回值为是否规划成功的布尔值 */
    {
      inter_points.push_back(points.at(i));
      double dist = (points.at(i + 1) - points.at(i)).norm();

      if (dist > dist_thresh)
      {
        int id_num = floor(dist / dist_thresh) + 1;

        for (int j = 1; j < id_num; ++j)
        {
          Eigen::Vector3d inter_pt =
              points.at(i) * (1.0 - double(j) / id_num) + points.at(i + 1) * double(j) / id_num;
          inter_points.push_back(inter_pt);
        }
      }
    }

    inter_points.push_back(points.back());

    // write position matrix
    int pt_num = inter_points.size();
    Eigen::MatrixXd pos(3, pt_num);
    for (int i = 0; i < pt_num; ++i)
      pos.col(i) = inter_points[i];

    Eigen::Vector3d zero(0, 0, 0);
    Eigen::VectorXd time(pt_num - 1);
    for (int i = 0; i < pt_num - 1; ++i)
    {
      time(i) = (pos.col(i + 1) - pos.col(i)).norm() / (pp_.max_vel_);
    }

    time(0) *= 2.0;
    time(time.rows() - 1) *= 2.0;

    PolynomialTraj gl_traj;
    if (pos.cols() >= 3)
      gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, end_vel, start_acc, end_acc, time);
    else if (pos.cols() == 2)
      gl_traj = PolynomialTraj::one_segment_traj_gen(start_pos, start_vel, start_acc, end_pos, end_vel, end_acc, time(0));
    else
      return false;

    auto time_now = rclcpp::Clock().now();

    global_data_.setGlobalTraj(gl_traj, time_now);

    return true;
  }

  bool EGOPlannerManager::refineTrajAlgo(UniformBspline &traj, vector<Eigen::Vector3d> &start_end_derivative, double ratio, double &ts, Eigen::MatrixXd &optimal_control_points)
  {
    double t_inc;

    Eigen::MatrixXd ctrl_pts; // = traj.getControlPoint()

    // std::cout << "ratio: " << ratio << std::endl;
    reparamBspline(traj, start_end_derivative, ratio, ctrl_pts, ts, t_inc);

    traj = UniformBspline(ctrl_pts, 3, ts);

    double t_step = traj.getTimeSum() / (ctrl_pts.cols() - 3);
    bspline_optimizer_->ref_pts_.clear();
    for (double t = 0; t < traj.getTimeSum() + 1e-4; t += t_step)
      bspline_optimizer_->ref_pts_.push_back(traj.evaluateDeBoorT(t));

    bool success = bspline_optimizer_->BsplineOptimizeTrajRefine(ctrl_pts, ts, optimal_control_points);

    return success;
  }

  void EGOPlannerManager::updateTrajInfo(const UniformBspline &position_traj, const rclcpp::Time time_now)
  {
    local_data_.start_time_ = time_now;
    local_data_.position_traj_ = position_traj;
    local_data_.velocity_traj_ = local_data_.position_traj_.getDerivative();
    local_data_.acceleration_traj_ = local_data_.velocity_traj_.getDerivative();
    local_data_.start_pos_ = local_data_.position_traj_.evaluateDeBoorT(0.0);
    local_data_.duration_ = local_data_.position_traj_.getTimeSum();
    local_data_.traj_id_ += 1;
  }

  void EGOPlannerManager::reparamBspline(UniformBspline &bspline, vector<Eigen::Vector3d> &start_end_derivative, double ratio,
                                         Eigen::MatrixXd &ctrl_pts, double &dt, double &time_inc)
  {
    double time_origin = bspline.getTimeSum();
    int seg_num = bspline.getControlPoint().cols() - 3;

    bspline.lengthenTime(ratio);
    double duration = bspline.getTimeSum();
    dt = duration / double(seg_num);
    time_inc = duration - time_origin;

    vector<Eigen::Vector3d> point_set;
    for (double time = 0.0; time <= duration + 1e-4; time += dt)
    {
      point_set.push_back(bspline.evaluateDeBoorT(time));
    }
    UniformBspline::parameterizeToBspline(dt, point_set, start_end_derivative, ctrl_pts);
  }

} // namespace ego_planner

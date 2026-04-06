
#include <ego_planner/ego_replan_fsm.h>
#include <cmath>
#include <chrono>
#include <limits>
#include <unordered_map>
#include <set>

namespace ego_planner
{

  void EGOReplanFSM::init(rclcpp::Node::SharedPtr &node)
  {
    node_ = node;
    
    current_wp_ = 0;
    exec_state_ = FSM_EXEC_STATE::INIT;
    have_target_ = false;
    have_odom_ = false;
    have_recv_pre_agent_ = false;
    neural_primary_waiting_for_seed_samples_ = false;

    node_->declare_parameter("fsm/flight_type", -1);
    node_->declare_parameter("fsm/thresh_replan_time", -1.0);
    node_->declare_parameter("fsm/thresh_no_replan_meter", -1.0);
    node_->declare_parameter("fsm/planning_horizon", -1.0);
    node_->declare_parameter("fsm/planning_horizen_time", -1.0);
    node_->declare_parameter("fsm/emergency_time", 1.0);
    node_->declare_parameter("fsm/realworld_experiment", false);
    node_->declare_parameter("fsm/fail_safe", true);
    node_->declare_parameter("fsm/use_neural_safety_guard", false);
    node_->declare_parameter("fsm/use_neural_optimizer_guidance", false);
    node_->declare_parameter("fsm/use_neural_primary", false);
    node_->declare_parameter("fsm/publish_classic_field_samples", true);
    node_->declare_parameter("fsm/use_neural_query_shadow", false);
    node_->declare_parameter("fsm/use_neural_direct_query_guidance", false);
    node_->declare_parameter("fsm/use_classic_shadow_as_neural_oracle", false);
    node_->declare_parameter("fsm/neural_safety_cost_threshold", 0.1);
    node_->declare_parameter("fsm/neural_safety_timeout", 0.5);
    node_->declare_parameter("fsm/neural_safety_replan_cooldown", 0.5);
    node_->declare_parameter("fsm/neural_optimizer_guidance_timeout", 0.5);
    node_->declare_parameter("fsm/neural_primary_timeout", 0.5);
    node_->declare_parameter("fsm/neural_query_shadow_timeout", 0.2);
    node_->declare_parameter("fsm/neural_query_shadow_refresh_interval", 0.12);
    node_->declare_parameter("fsm/neural_primary_snapshot_grace", 0.25);
    node_->declare_parameter("fsm/neural_direct_query_safe_margin", 0.28);
    node_->declare_parameter("fsm/neural_direct_query_weight_scale", 0.35);
    node_->declare_parameter("fsm/neural_direct_query_min_penalty", 1.0e-2);
    node_->declare_parameter("fsm/neural_direct_query_sample_dt", 0.05);
    node_->declare_parameter("fsm/neural_direct_query_max_samples", 8);
    node_->declare_parameter("fsm/neural_direct_query_max_query_points", 48);
    node_->declare_parameter("fsm/neural_direct_query_envelope_radius", 0.35);
    node_->declare_parameter("fsm/neural_min_support", 0.5);
    node_->declare_parameter("fsm/neural_max_low_support_ratio", 0.35);
    node_->declare_parameter("fsm/neural_hover_clearance", 0.2);
    node_->declare_parameter("fsm/neural_support_gate_clearance", 0.45);
    node_->declare_parameter("fsm/neural_support_uncertainty_penalty", 0.10);
    node_->declare_parameter("fsm/neural_support_uncertainty_gain", 6.0);
    node_->declare_parameter("fsm/neural_max_consecutive_plan_failures", 20);

    node_->get_parameter("fsm/flight_type", target_type_);
    node_->get_parameter("fsm/thresh_replan_time", replan_thresh_);
    node_->get_parameter("fsm/thresh_no_replan_meter", no_replan_thresh_);
    node_->get_parameter("fsm/planning_horizon", planning_horizen_);
    node_->get_parameter("fsm/planning_horizen_time", planning_horizen_time_);
    node_->get_parameter("fsm/emergency_time", emergency_time_);
    node_->get_parameter("fsm/realworld_experiment", flag_realworld_experiment_);
    node_->get_parameter("fsm/fail_safe", enable_fail_safe_);
    node_->get_parameter("fsm/use_neural_safety_guard", use_neural_safety_guard_);
    node_->get_parameter("fsm/use_neural_optimizer_guidance", use_neural_optimizer_guidance_);
    node_->get_parameter("fsm/use_neural_primary", use_neural_primary_);
    node_->get_parameter("fsm/publish_classic_field_samples", publish_classic_field_samples_);
    node_->get_parameter("fsm/use_neural_query_shadow", use_neural_query_shadow_);
    node_->get_parameter("fsm/use_neural_direct_query_guidance", use_neural_direct_query_guidance_);
    node_->get_parameter("fsm/use_classic_shadow_as_neural_oracle", use_classic_shadow_as_neural_oracle_);
    node_->get_parameter("fsm/neural_safety_cost_threshold", neural_safety_cost_threshold_);
    node_->get_parameter("fsm/neural_safety_timeout", neural_safety_timeout_);
    node_->get_parameter("fsm/neural_safety_replan_cooldown", neural_safety_replan_cooldown_);
    node_->get_parameter("fsm/neural_optimizer_guidance_timeout", neural_optimizer_guidance_timeout_);
    node_->get_parameter("fsm/neural_primary_timeout", neural_primary_timeout_);
    node_->get_parameter("fsm/neural_query_shadow_timeout", neural_query_shadow_timeout_);
    node_->get_parameter("fsm/neural_query_shadow_refresh_interval", neural_query_shadow_refresh_interval_);
    node_->get_parameter("fsm/neural_primary_snapshot_grace", neural_primary_snapshot_grace_);
    node_->get_parameter("fsm/neural_direct_query_safe_margin", neural_direct_query_safe_margin_);
    node_->get_parameter("fsm/neural_direct_query_weight_scale", neural_direct_query_weight_scale_);
    node_->get_parameter("fsm/neural_direct_query_min_penalty", neural_direct_query_min_penalty_);
    node_->get_parameter("fsm/neural_direct_query_sample_dt", neural_direct_query_sample_dt_);
    node_->get_parameter("fsm/neural_direct_query_max_samples", neural_direct_query_max_samples_);
    node_->get_parameter("fsm/neural_direct_query_max_query_points", neural_direct_query_max_query_points_);
    node_->get_parameter("fsm/neural_direct_query_envelope_radius", neural_direct_query_envelope_radius_);
    node_->get_parameter("fsm/neural_min_support", neural_min_support_);
    node_->get_parameter("fsm/neural_max_low_support_ratio", neural_max_low_support_ratio_);
    node_->get_parameter("fsm/neural_hover_clearance", neural_hover_clearance_);
    node_->get_parameter("fsm/neural_support_gate_clearance", neural_support_gate_clearance_);
    node_->get_parameter("fsm/neural_support_uncertainty_penalty", neural_support_uncertainty_penalty_);
    node_->get_parameter("fsm/neural_support_uncertainty_gain", neural_support_uncertainty_gain_);
    node_->get_parameter("fsm/neural_max_consecutive_plan_failures", neural_max_consecutive_plan_failures_);

    have_trigger_ = !flag_realworld_experiment_;

    node_->declare_parameter("fsm/waypoint_num", -1);
    node_->get_parameter("fsm/waypoint_num", waypoint_num_);

    for (int i = 0; i < waypoint_num_; i++)
    {
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_x", -1.0);
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_y", -1.0);
      node_->declare_parameter("fsm/waypoint" + to_string(i) + "_z", -1.0);

      node_->get_parameter("fsm/waypoint" + to_string(i) + "_x", waypoints_[i][0]);
      node_->get_parameter("fsm/waypoint" + to_string(i) + "_y", waypoints_[i][1]);
      node_->get_parameter("fsm/waypoint" + to_string(i) + "_z", waypoints_[i][2]);
    }

    /* initialize main modules */
    visualization_.reset(new PlanningVisualization(node_));

    planner_manager_.reset(new EGOPlannerManager);

    planner_manager_->initPlanModules(node_, visualization_);

    planner_manager_->deliverTrajToOptimizer(); // store trajectories
    planner_manager_->setDroneIdtoOpt();

    /* callback*/
    exec_timer_ = node_->create_wall_timer(std::chrono::milliseconds(10),
                                           std::bind(&EGOReplanFSM::execFSMCallback, this));

    safety_timer_ = node_->create_wall_timer(std::chrono::milliseconds(50),
                                             std::bind(&EGOReplanFSM::checkCollisionCallback, this));

    odom_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
        "odom_world",
        1,
        [this](const std::shared_ptr<const nav_msgs::msg::Odometry> &msg)
        {
          this->odometryCallback(msg);
        });
    // std::bind(&EGOReplanFSM::odometryCallback, this, std::placeholders::_1));

    if (planner_manager_->pp_.drone_id >= 1)
    {
      string sub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id - 1) + string("_planning/swarm_trajs");
      swarm_trajs_sub_ = node_->create_subscription<traj_utils::msg::MultiBsplines>(
          sub_topic_name,
          10,
          [this](const std::shared_ptr<const traj_utils::msg::MultiBsplines> &msg)
          {
            this->swarmTrajsCallback(msg);
          });
    }

    // ros2 中topic名字中不能出现负号，单机id是-1需要处理
    // string pub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id) + string("_planning/swarm_trajs");
    string pub_topic_name;
    if (planner_manager_->pp_.drone_id <= -1)
    {
      RCLCPP_INFO(node_->get_logger(), "single drone:%d", planner_manager_->pp_.drone_id);
      pub_topic_name = string("/drone_") + "single" + string("_planning/swarm_trajs");
    }else
    {
      pub_topic_name = string("/drone_") + std::to_string(planner_manager_->pp_.drone_id) + string("_planning/swarm_trajs");
    }
    
    swarm_trajs_pub_ = node_->create_publisher<traj_utils::msg::MultiBsplines>(pub_topic_name, 10);

    broadcast_bspline_pub_ = node_->create_publisher<traj_utils::msg::Bspline>("planning/broadcast_bspline_from_planner", 10);
    broadcast_bspline_sub_ = node_->create_subscription<traj_utils::msg::Bspline>(
        "planning/broadcast_bspline_to_planner",
        100,
        [this](const std::shared_ptr<const traj_utils::msg::Bspline> &msg)
        {
          this->BroadcastBsplineCallback(msg);
        });

    if (use_neural_safety_guard_)
    {
      neural_cost_sub_ = node_->create_subscription<std_msgs::msg::Float32>(
          "learning/neural_obstacle_cost",
          10,
          [this](const std::shared_ptr<const std_msgs::msg::Float32> &msg)
          {
            this->neuralCostCallback(msg);
          });
      RCLCPP_INFO(node_->get_logger(),
                  "Neural safety guard enabled. threshold=%.4f timeout=%.3f cooldown=%.3f",
                  neural_safety_cost_threshold_, neural_safety_timeout_, neural_safety_replan_cooldown_);
    }

    if (use_neural_optimizer_guidance_)
    {
      neural_field_samples_sub_ = node_->create_subscription<std_msgs::msg::Float32MultiArray>(
          "learning/neural_field_samples",
          10,
          [this](const std::shared_ptr<const std_msgs::msg::Float32MultiArray> &msg)
          {
            this->neuralFieldSamplesCallback(msg);
          });
      RCLCPP_INFO(node_->get_logger(),
                  "Neural optimizer guidance enabled. sample_timeout=%.3f",
                  neural_optimizer_guidance_timeout_);
    }

    if (use_neural_query_shadow_ || use_neural_direct_query_guidance_ || use_neural_primary_)
    {
      if (!use_classic_shadow_as_neural_oracle_)
      {
        neural_query_shadow_client_ =
            node_->create_client<learning_frontend::srv::BatchDistanceFieldQuery>("learning/query_distance_field");
      }
      if (use_neural_query_shadow_)
      {
        RCLCPP_INFO(node_->get_logger(),
                    "Neural query shadow enabled. timeout=%.3f",
                    neural_query_shadow_timeout_);
      }
      if (use_neural_direct_query_guidance_)
      {
        RCLCPP_INFO(node_->get_logger(),
                    "Neural direct-query guidance enabled. timeout=%.3f safe_margin=%.3f weight_scale=%.3f min_penalty=%.4f sample_dt=%.3f max_samples=%d max_query_points=%d envelope_radius=%.3f",
                    neural_query_shadow_timeout_,
                    neural_direct_query_safe_margin_,
                    neural_direct_query_weight_scale_,
                    neural_direct_query_min_penalty_,
                    neural_direct_query_sample_dt_,
                    neural_direct_query_max_samples_,
                    neural_direct_query_max_query_points_,
                    neural_direct_query_envelope_radius_);
      }
      if (use_neural_primary_)
      {
      RCLCPP_INFO(node_->get_logger(),
                    "Neural-primary obstacle oracle enabled. timeout=%.3f refresh=%.3f grace=%.3f min_support=%.3f max_low_support_ratio=%.3f hover_clearance=%.3f support_gate_clearance=%.3f source=%s",
                    neural_primary_timeout_,
                    neural_query_shadow_refresh_interval_,
                    neural_primary_snapshot_grace_,
                    neural_min_support_,
                    neural_max_low_support_ratio_,
                    neural_hover_clearance_,
                    neural_support_gate_clearance_,
                    use_classic_shadow_as_neural_oracle_ ? "classic_shadow" : "neural_monitor");
      }
    }

    bspline_pub_ = node_->create_publisher<traj_utils::msg::Bspline>("planning/bspline", 10);
    data_disp_pub_ = node_->create_publisher<traj_utils::msg::DataDisp>("planning/data_display", 100);
    classic_field_samples_pub_ = node_->create_publisher<std_msgs::msg::Float32MultiArray>("learning/classic_field_samples", 10);

    if (target_type_ == TARGET_TYPE::MANUAL_TARGET)
    {
      waypoint_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
          "/move_base_simple/goal",
          1,
          [this](const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
          {
            this->waypointCallback(msg);
          });
    }
    else if (target_type_ == TARGET_TYPE::PRESET_TARGET)
    {
      trigger_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
          "/traj_start_trigger",
          1,
          [this](const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
          {
            this->triggerCallback(msg);
          });

      RCLCPP_INFO(node_->get_logger(), "Wait for 1 second.");
      int count = 0;
      while (rclcpp::ok() && count++ < 1000)
      {
        rclcpp::spin_some(node_);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      RCLCPP_WARN(node_->get_logger(), "Waiting for trigger from [n3ctrl] from RC");

      while (rclcpp::ok() && (!have_odom_ || !have_trigger_))
      {
        rclcpp::spin_some(node_);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      readGivenWps();
    }
    else
      cout << "Wrong target_type_ value! target_type_=" << target_type_ << endl;
  }

  void EGOReplanFSM::readGivenWps()

  {
    if (waypoint_num_ <= 0)
    {
      RCLCPP_ERROR(node_->get_logger(), "Wrong waypoint_num_ = %d", waypoint_num_);
      return;
    }

    wps_.resize(waypoint_num_);
    for (int i = 0; i < waypoint_num_; i++)
    {
      wps_[i](0) = waypoints_[i][0];
      wps_[i](1) = waypoints_[i][1];
      wps_[i](2) = waypoints_[i][2];
    }

    // 用 visualization_->displayGoalPoint() 方法对waypoint进行可视化
    for (size_t i = 0; i < (size_t)waypoint_num_; i++)
    {
      visualization_->displayGoalPoint(wps_[i], Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, i);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // plan first global waypoint
    wp_id_ = 0;
    planNextWaypoint(wps_[wp_id_]);
  }

  void EGOReplanFSM::planNextWaypoint(const Eigen::Vector3d next_wp)
  {
    bool success = false;
    success = planner_manager_->planGlobalTraj(odom_pos_, odom_vel_, Eigen::Vector3d::Zero(), next_wp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

    if (success)
    {
      end_pt_ = next_wp;

      constexpr double step_size_t = 0.1;
      int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
      vector<Eigen::Vector3d> gloabl_traj(i_end);
      for (int i = 0; i < i_end; i++)
      {
        gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
      }

      end_vel_.setZero();
      have_target_ = true;
      have_new_target_ = true;

      /*** FSM状态转换 ***/
      if (exec_state_ == WAIT_TARGET)
        changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
      else
      {
        while (exec_state_ != EXEC_TRAJ)
        {
          rclcpp::spin_some(node_);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        changeFSMExecState(REPLAN_TRAJ, "TRIG");
      }

      visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    }
    else
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory!");
    }
  }

  void EGOReplanFSM::triggerCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
  {
    have_trigger_ = true;
    cout << "Triggered!" << endl;
    init_pt_ = odom_pos_;
  }

  void EGOReplanFSM::waypointCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg)
  {
    if (msg->pose.position.z < -0.1)
      return;

    cout << "Triggered!" << endl;

    init_pt_ = odom_pos_;

    Eigen::Vector3d end_wp(msg->pose.position.x, msg->pose.position.y, 1.0);

    planNextWaypoint(end_wp);
  }

  void EGOReplanFSM::odometryCallback(const std::shared_ptr<const nav_msgs::msg::Odometry> &msg)
  {
    odom_pos_(0) = msg->pose.pose.position.x;
    odom_pos_(1) = msg->pose.pose.position.y;
    odom_pos_(2) = msg->pose.pose.position.z;

    odom_vel_(0) = msg->twist.twist.linear.x;
    odom_vel_(1) = msg->twist.twist.linear.y;
    odom_vel_(2) = msg->twist.twist.linear.z;

    // odom_acc_ = estimateAcc( msg );

    odom_orient_.w() = msg->pose.pose.orientation.w;
    odom_orient_.x() = msg->pose.pose.orientation.x;
    odom_orient_.y() = msg->pose.pose.orientation.y;
    odom_orient_.z() = msg->pose.pose.orientation.z;

    have_odom_ = true;
  }

  void EGOReplanFSM::neuralCostCallback(const std::shared_ptr<const std_msgs::msg::Float32> &msg)
  {
    latest_neural_cost_ = msg->data;
    latest_neural_cost_stamp_ = rclcpp::Clock().now();
    have_neural_cost_ = true;
  }

  void EGOReplanFSM::neuralFieldSamplesCallback(const std::shared_ptr<const std_msgs::msg::Float32MultiArray> &msg)
  {
    constexpr size_t LEGACY_FIELD_SAMPLE_WIDTH = 8;
    constexpr size_t INDEXED_FIELD_SAMPLE_WIDTH = 9;
    size_t field_sample_width = 0;
    if (msg->data.size() % INDEXED_FIELD_SAMPLE_WIDTH == 0)
    {
      field_sample_width = INDEXED_FIELD_SAMPLE_WIDTH;
    }
    else if (msg->data.size() % LEGACY_FIELD_SAMPLE_WIDTH == 0)
    {
      field_sample_width = LEGACY_FIELD_SAMPLE_WIDTH;
    }
    if (field_sample_width == 0)
    {
      RCLCPP_WARN(node_->get_logger(),
                  "Ignore malformed neural field samples. data_size=%zu",
                  msg->data.size());
      return;
    }

    std::vector<Eigen::Vector3d> query_points;
    std::vector<Eigen::Vector3d> clearance_gradients;
    std::vector<double> clearances;
    std::vector<double> supports;
    std::vector<double> penalties;
    std::vector<int> control_point_indices;
    size_t sample_count = msg->data.size() / field_sample_width;
    query_points.reserve(sample_count);
    clearance_gradients.reserve(sample_count);
    clearances.reserve(sample_count);
    supports.reserve(sample_count);
    penalties.reserve(sample_count);
    control_point_indices.reserve(sample_count);

    for (size_t i = 0; i < sample_count; ++i)
    {
      size_t offset = i * field_sample_width;
      Eigen::Vector3d query_point(msg->data[offset + 0], msg->data[offset + 1], msg->data[offset + 2]);
      Eigen::Vector3d clearance_gradient(msg->data[offset + 3], msg->data[offset + 4], msg->data[offset + 5]);
      double clearance = msg->data[offset + 6];
      double penalty = msg->data[offset + 7];
      int control_point_index = -1;
      if (field_sample_width == INDEXED_FIELD_SAMPLE_WIDTH)
      {
        control_point_index = static_cast<int>(std::lround(msg->data[offset + 8]));
      }

      if (!query_point.allFinite() || !clearance_gradient.allFinite())
      {
        continue;
      }
      if (!std::isfinite(clearance) || !std::isfinite(penalty))
      {
        continue;
      }

      query_points.push_back(query_point);
      clearance_gradients.push_back(clearance_gradient);
      clearances.push_back(clearance);
      supports.push_back(1.0);
      penalties.push_back(penalty);
      control_point_indices.push_back(control_point_index);
    }

    if (query_points.empty())
    {
      latest_monitor_guidance_points_.clear();
      latest_monitor_guidance_gradients_.clear();
      latest_monitor_guidance_clearances_.clear();
      latest_monitor_guidance_supports_.clear();
      latest_monitor_guidance_penalties_.clear();
      latest_monitor_guidance_control_point_indices_.clear();
      planner_manager_->clearNeuralObstacleSamples();
      have_neural_field_samples_ = false;
      return;
    }

    latest_monitor_guidance_points_ = query_points;
    latest_monitor_guidance_gradients_ = clearance_gradients;
    latest_monitor_guidance_clearances_ = clearances;
    latest_monitor_guidance_supports_ = supports;
    latest_monitor_guidance_penalties_ = penalties;
    latest_monitor_guidance_control_point_indices_ = control_point_indices;
    planner_manager_->setNeuralObstacleSamples(
        query_points,
        clearance_gradients,
        clearances,
        supports,
        penalties,
        control_point_indices);
    latest_neural_field_samples_stamp_ = rclcpp::Clock().now();
    have_neural_field_samples_ = true;
    size_t indexed_sample_count = 0;
    for (int control_point_index : control_point_indices)
    {
      if (control_point_index >= 0)
      {
        ++indexed_sample_count;
      }
    }
    RCLCPP_INFO_THROTTLE(node_->get_logger(),
                         *node_->get_clock(),
                         2000,
                         "Received %zu neural field samples for optimizer guidance (%zu indexed).",
                         query_points.size(),
                         indexed_sample_count);
  }

  void EGOReplanFSM::compareMonitorAndClassicGuidance(
      const std::vector<Eigen::Vector3d> &classic_query_points,
      const std::vector<Eigen::Vector3d> &classic_clearance_gradients,
      const std::vector<int> &classic_control_point_indices)
  {
    if (latest_monitor_guidance_points_.empty() ||
        latest_monitor_guidance_gradients_.empty() ||
        latest_monitor_guidance_control_point_indices_.empty() ||
        classic_query_points.empty() ||
        classic_clearance_gradients.empty() ||
        classic_control_point_indices.empty())
    {
      return;
    }

    const rclcpp::Time now = rclcpp::Clock().now();
    if ((now - latest_neural_field_samples_stamp_).seconds() > neural_optimizer_guidance_timeout_)
    {
      return;
    }

    std::unordered_map<int, size_t> classic_by_index;
    for (size_t i = 0; i < classic_control_point_indices.size(); ++i)
    {
      if (classic_control_point_indices[i] >= 0)
      {
        classic_by_index[classic_control_point_indices[i]] = i;
      }
    }

    size_t matches = 0;
    size_t aligned_count = 0;
    size_t opposite_count = 0;
    double cosine_sum = 0.0;
    double abs_cosine_sum = 0.0;

    for (size_t i = 0; i < latest_monitor_guidance_points_.size(); ++i)
    {
      const Eigen::Vector3d &neural_direction = latest_monitor_guidance_gradients_[i];
      if (!neural_direction.allFinite() || neural_direction.norm() <= 1.0e-6)
      {
        continue;
      }

      size_t classic_idx = std::numeric_limits<size_t>::max();
      const int control_point_index = i < latest_monitor_guidance_control_point_indices_.size()
                                          ? latest_monitor_guidance_control_point_indices_[i]
                                          : -1;
      if (control_point_index >= 0)
      {
        auto it = classic_by_index.find(control_point_index);
        if (it != classic_by_index.end())
        {
          classic_idx = it->second;
        }
      }
      if (classic_idx == std::numeric_limits<size_t>::max())
      {
        double best_dist = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < classic_query_points.size(); ++j)
        {
          const double dist = (latest_monitor_guidance_points_[i] - classic_query_points[j]).norm();
          if (dist < best_dist)
          {
            best_dist = dist;
            classic_idx = j;
          }
        }
        if (best_dist > 0.45)
        {
          continue;
        }
      }

      const Eigen::Vector3d &classic_direction = classic_clearance_gradients[classic_idx];
      if (!classic_direction.allFinite() || classic_direction.norm() <= 1.0e-6)
      {
        continue;
      }

      const double cosine =
          std::clamp(neural_direction.normalized().dot(classic_direction.normalized()), -1.0, 1.0);
      ++matches;
      cosine_sum += cosine;
      abs_cosine_sum += std::abs(cosine);
      if (cosine > 0.5)
      {
        ++aligned_count;
      }
      if (cosine < 0.0)
      {
        ++opposite_count;
      }
    }

    if (matches == 0)
    {
      return;
    }

    ++guidance_direction_compare_events_;
    guidance_direction_compare_total_matches_ += matches;
    guidance_direction_compare_aligned_count_ += aligned_count;
    guidance_direction_compare_opposite_count_ += opposite_count;
    guidance_direction_compare_sum_cosine_ += cosine_sum;
    guidance_direction_compare_sum_abs_cosine_ += abs_cosine_sum;

    const double event_mean_cosine = cosine_sum / static_cast<double>(matches);
    const double running_mean_cosine =
        guidance_direction_compare_sum_cosine_ / static_cast<double>(guidance_direction_compare_total_matches_);
    const double running_opposite_ratio =
        static_cast<double>(guidance_direction_compare_opposite_count_) /
        static_cast<double>(guidance_direction_compare_total_matches_);
    const double running_aligned_ratio =
        static_cast<double>(guidance_direction_compare_aligned_count_) /
        static_cast<double>(guidance_direction_compare_total_matches_);

    RCLCPP_INFO(node_->get_logger(),
                "Neural/classic guidance compare: event=%zu matches=%zu event_mean_cos=%.3f running_mean_cos=%.3f aligned_ratio=%.3f opposite_ratio=%.3f",
                guidance_direction_compare_events_,
                matches,
                event_mean_cosine,
                running_mean_cosine,
                running_aligned_ratio,
                running_opposite_ratio);
  }

  void EGOReplanFSM::publishClassicFieldSamples()
  {
    if (!classic_field_samples_pub_)
    {
      return;
    }

    std::vector<Eigen::Vector3d> query_points;
    std::vector<Eigen::Vector3d> clearance_gradients;
    std::vector<double> clearances;
    std::vector<double> penalties;
    std::vector<int> control_point_indices;
    planner_manager_->getClassicalFieldSamples(
        query_points,
        clearance_gradients,
        clearances,
        penalties,
        control_point_indices);

    std_msgs::msg::Float32MultiArray msg;
    const size_t sample_count = std::min(
        std::min(query_points.size(), clearance_gradients.size()),
        std::min(clearances.size(), std::min(penalties.size(), control_point_indices.size())));
    msg.data.reserve(sample_count * 9);
    for (size_t i = 0; i < sample_count; ++i)
    {
      const auto &query_point = query_points[i];
      const auto &gradient = clearance_gradients[i];
      if (!query_point.allFinite() || !gradient.allFinite())
      {
        continue;
      }
      msg.data.push_back(static_cast<float>(query_point.x()));
      msg.data.push_back(static_cast<float>(query_point.y()));
      msg.data.push_back(static_cast<float>(query_point.z()));
      msg.data.push_back(static_cast<float>(gradient.x()));
      msg.data.push_back(static_cast<float>(gradient.y()));
      msg.data.push_back(static_cast<float>(gradient.z()));
      msg.data.push_back(static_cast<float>(clearances[i]));
      msg.data.push_back(static_cast<float>(penalties[i]));
      msg.data.push_back(static_cast<float>(control_point_indices[i]));
    }
    classic_field_samples_pub_->publish(msg);
    compareMonitorAndClassicGuidance(query_points, clearance_gradients, control_point_indices);
  }

  void EGOReplanFSM::publishClassicFieldSamplesForQueryPoints(
      const std::vector<Eigen::Vector3d> &query_points,
      const std::vector<int> &control_point_indices)
  {
    if (!classic_field_samples_pub_ || !planner_manager_ || query_points.empty())
    {
      return;
    }

    std::vector<Eigen::Vector3d> clearance_gradients;
    std::vector<double> clearances;
    std::vector<double> supports;
    planner_manager_->evaluateClassicalFieldAtQueryPoints(
        query_points,
        clearance_gradients,
        clearances,
        supports);

    const size_t sample_count = std::min(
        std::min(query_points.size(), clearance_gradients.size()),
        std::min(clearances.size(), supports.size()));
    if (sample_count == 0)
    {
      return;
    }

    const double reference_clearance = std::max(0.0, planner_manager_->getObstacleClearance());
    std_msgs::msg::Float32MultiArray msg;
    msg.data.reserve(sample_count * 9);
    for (size_t i = 0; i < sample_count; ++i)
    {
      const auto &query_point = query_points[i];
      const auto &gradient = clearance_gradients[i];
      const double clearance = clearances[i];
      const double support = supports[i];
      if (!query_point.allFinite() || !gradient.allFinite() ||
          !std::isfinite(clearance) || !std::isfinite(support) || support <= 0.0)
      {
        continue;
      }

      const double slack = std::max(0.0, reference_clearance - clearance);
      const double penalty = slack * slack;
      const int control_point_index =
          i < control_point_indices.size() ? control_point_indices[i] : -1;
      msg.data.push_back(static_cast<float>(query_point.x()));
      msg.data.push_back(static_cast<float>(query_point.y()));
      msg.data.push_back(static_cast<float>(query_point.z()));
      msg.data.push_back(static_cast<float>(gradient.x()));
      msg.data.push_back(static_cast<float>(gradient.y()));
      msg.data.push_back(static_cast<float>(gradient.z()));
      msg.data.push_back(static_cast<float>(clearance));
      msg.data.push_back(static_cast<float>(penalty));
      msg.data.push_back(static_cast<float>(control_point_index));
    }

    if (!msg.data.empty())
    {
      classic_field_samples_pub_->publish(msg);
    }
  }

  void EGOReplanFSM::clearDirectQueryGuidanceCache()
  {
    direct_query_guidance_points_.clear();
    direct_query_guidance_gradients_.clear();
    direct_query_guidance_clearances_.clear();
    direct_query_guidance_supports_.clear();
    direct_query_guidance_penalties_.clear();
    direct_query_guidance_control_point_indices_.clear();
    have_direct_query_guidance_ = false;
    latest_direct_query_guidance_traj_id_ = -1;
  }

  bool EGOReplanFSM::cacheDirectQueryGuidanceSamples(
      const learning_frontend::srv::BatchDistanceFieldQuery::Response &response,
      const std::vector<Eigen::Vector3d> &query_points,
      const std::vector<int> &control_point_indices,
      int traj_id,
      const std::string &source_tag)
  {
    if (response.distances.size() != query_points.size() ||
        response.distances.size() != control_point_indices.size() ||
        response.distances.size() != response.gradients_world.size())
    {
      RCLCPP_WARN(node_->get_logger(),
                  "Direct-query response size mismatch for %s traj_id=%d. distances=%zu query_points=%zu control_point_indices=%zu gradients=%zu",
                  source_tag.c_str(),
                  traj_id,
                  response.distances.size(),
                  query_points.size(),
                  control_point_indices.size(),
                  response.gradients_world.size());
      return false;
    }

    struct DirectGuidanceCandidate
    {
      Eigen::Vector3d query_point;
      Eigen::Vector3d gradient;
      double clearance;
      double support;
      double penalty;
      int control_point_index;
    };

    std::vector<DirectGuidanceCandidate> candidates;
    candidates.reserve(response.distances.size());
    double max_penalty = 0.0;
    double min_clearance = std::numeric_limits<double>::infinity();
    double min_support = 1.0;
    double mean_support = 0.0;
    size_t low_support_count = 0;
    size_t valid_stats_count = 0;

    if (!response.latent.empty() && response.observation_source != "classic_shadow")
    {
      latest_direct_query_latent_.assign(response.latent.begin(), response.latent.end());
      latest_direct_query_context_position_ = odom_pos_;
      latest_direct_query_context_orientation_ = odom_orient_;
      latest_direct_query_context_stamp_ = rclcpp::Clock().now();
      latest_direct_query_context_traj_id_ = traj_id;
      have_direct_query_context_ = true;
    }
    else if (response.observation_source == "classic_shadow")
    {
      latest_direct_query_latent_.clear();
      latest_direct_query_context_traj_id_ = -1;
      have_direct_query_context_ = false;
    }

    for (size_t i = 0; i < response.distances.size(); ++i)
    {
      const double clearance = response.distances[i];
      const double support =
          i < response.supports.size() && std::isfinite(response.supports[i]) ? response.supports[i] : 0.0;
      const auto &gradient_msg = response.gradients_world[i];
      if (!std::isfinite(clearance) ||
          !std::isfinite(support) ||
          !std::isfinite(gradient_msg.x) ||
          !std::isfinite(gradient_msg.y) ||
          !std::isfinite(gradient_msg.z))
      {
        continue;
      }

      min_clearance = std::min(min_clearance, clearance);
      min_support = std::min(min_support, support);
      mean_support += support;
      if (support < neural_min_support_)
      {
        ++low_support_count;
      }
      ++valid_stats_count;

      if (!use_classic_shadow_as_neural_oracle_ && support < neural_min_support_)
      {
        continue;
      }

      Eigen::Vector3d gradient(gradient_msg.x, gradient_msg.y, gradient_msg.z);
      double gradient_norm = gradient.norm();
      if (gradient_norm <= 1.0e-6)
      {
        continue;
      }

      double slack = std::max(0.0, neural_direct_query_safe_margin_ - clearance);
      double penalty = slack * slack;
      max_penalty = std::max(max_penalty, penalty);
      if (!use_neural_primary_ && penalty < neural_direct_query_min_penalty_)
      {
        continue;
      }

      candidates.push_back(
          {query_points[i],
           gradient / gradient_norm,
           clearance,
           support,
           penalty,
           control_point_indices[i]});
    }

    if (valid_stats_count == 0)
    {
      RCLCPP_WARN(node_->get_logger(),
                  "Direct-query response for %s traj_id=%d did not contain any finite samples.",
                  source_tag.c_str(),
                  traj_id);
      return false;
    }

    mean_support /= static_cast<double>(valid_stats_count);
    const double low_support_ratio =
        static_cast<double>(low_support_count) / static_cast<double>(valid_stats_count);

    have_direct_query_snapshot_ = true;
    latest_direct_query_snapshot_stamp_ = rclcpp::Clock().now();
    latest_direct_query_snapshot_traj_id_ = traj_id;
    latest_direct_query_snapshot_min_clearance_ = min_clearance;
    latest_direct_query_snapshot_min_support_ = min_support;
    latest_direct_query_snapshot_mean_support_ = mean_support;
    latest_direct_query_snapshot_low_support_ratio_ = low_support_ratio;
    latest_direct_query_snapshot_sample_count_ = valid_stats_count;
    latest_direct_query_snapshot_active_sample_count_ = candidates.size();
    latest_direct_query_snapshot_has_active_samples_ = !candidates.empty();

    clearDirectQueryGuidanceCache();
    if (candidates.empty())
    {
      RCLCPP_INFO_THROTTLE(node_->get_logger(),
                           *node_->get_clock(),
                           2000,
                           "Direct-query snapshot for %s traj_id=%d is valid but has no active obstacle samples. max_penalty=%.4f min_clearance=%.3f mean_support=%.3f low_support_ratio=%.3f",
                           source_tag.c_str(),
                           traj_id,
                           max_penalty,
                           min_clearance,
                           mean_support,
                           low_support_ratio);
      return true;
    }

    if (!use_neural_primary_)
    {
      std::sort(
          candidates.begin(),
          candidates.end(),
          [](const DirectGuidanceCandidate &lhs, const DirectGuidanceCandidate &rhs)
          {
            return lhs.penalty > rhs.penalty;
          });
      if (neural_direct_query_max_samples_ > 0 &&
          candidates.size() > static_cast<size_t>(neural_direct_query_max_samples_))
      {
        std::vector<DirectGuidanceCandidate> filtered_candidates;
        filtered_candidates.reserve(static_cast<size_t>(neural_direct_query_max_samples_));
        std::set<int> selected_control_point_indices;
        for (const auto &candidate : candidates)
        {
          if (candidate.control_point_index >= 0 &&
              selected_control_point_indices.count(candidate.control_point_index) > 0)
          {
            continue;
          }
          filtered_candidates.push_back(candidate);
          if (candidate.control_point_index >= 0)
          {
            selected_control_point_indices.insert(candidate.control_point_index);
          }
          if (filtered_candidates.size() >= static_cast<size_t>(neural_direct_query_max_samples_))
          {
            break;
          }
        }
        candidates.swap(filtered_candidates);
      }
    }

    direct_query_guidance_points_.reserve(candidates.size());
    direct_query_guidance_gradients_.reserve(candidates.size());
    direct_query_guidance_clearances_.reserve(candidates.size());
    direct_query_guidance_supports_.reserve(candidates.size());
    direct_query_guidance_penalties_.reserve(candidates.size());
    direct_query_guidance_control_point_indices_.reserve(candidates.size());
    for (const auto &candidate : candidates)
    {
      direct_query_guidance_points_.push_back(candidate.query_point);
      direct_query_guidance_gradients_.push_back(candidate.gradient);
      direct_query_guidance_clearances_.push_back(candidate.clearance);
      direct_query_guidance_supports_.push_back(candidate.support);
      direct_query_guidance_penalties_.push_back(candidate.penalty);
      direct_query_guidance_control_point_indices_.push_back(candidate.control_point_index);
    }
    latest_direct_query_guidance_stamp_ = rclcpp::Clock().now();
    latest_direct_query_guidance_traj_id_ = traj_id;
    have_direct_query_guidance_ = true;

    RCLCPP_INFO_THROTTLE(node_->get_logger(),
                         *node_->get_clock(),
                         2000,
                         "Cached %zu direct-query neural samples from %s traj_id=%d. primary=%d max_penalty=%.4f",
                         direct_query_guidance_points_.size(),
                         source_tag.c_str(),
                         latest_direct_query_guidance_traj_id_,
                         use_neural_primary_,
                         max_penalty);
    return true;
  }

  void EGOReplanFSM::ingestDistanceFieldQueryResponse(
      const learning_frontend::srv::BatchDistanceFieldQuery::Response &response,
      int traj_id,
      double roundtrip_ms)
  {
    double min_clearance = std::numeric_limits<double>::infinity();
    double mean_clearance = 0.0;
    double mean_grad_norm = 0.0;
    double min_support = 1.0;
    double mean_support = 0.0;
    size_t low_support_count = 0;
    for (size_t i = 0; i < response.distances.size(); ++i)
    {
      const double clearance = response.distances[i];
      min_clearance = std::min(min_clearance, clearance);
      mean_clearance += clearance;
      const double support =
          i < response.supports.size() && std::isfinite(response.supports[i]) ? response.supports[i] : 0.0;
      min_support = std::min(min_support, support);
      mean_support += support;
      if (support < neural_min_support_)
      {
        ++low_support_count;
      }
      const auto &gradient = response.gradients_world[i];
      mean_grad_norm += std::sqrt(
          gradient.x * gradient.x + gradient.y * gradient.y + gradient.z * gradient.z);
    }
    if (!response.distances.empty())
    {
      mean_clearance /= static_cast<double>(response.distances.size());
      mean_grad_norm /= static_cast<double>(response.distances.size());
      mean_support /= static_cast<double>(response.distances.size());
    }
    else
    {
      min_clearance = 0.0;
      min_support = 0.0;
    }

    const double low_support_ratio =
        response.distances.empty() ? 1.0 : static_cast<double>(low_support_count) / static_cast<double>(response.distances.size());

    if (traj_id >= 0)
    {
      have_neural_primary_snapshot_ = true;
      latest_neural_primary_snapshot_stamp_ = rclcpp::Clock().now();
      latest_neural_primary_snapshot_traj_id_ = traj_id;
      latest_neural_primary_min_clearance_ = min_clearance;
      latest_neural_primary_min_support_ = min_support;
      latest_neural_primary_mean_support_ = mean_support;
      latest_neural_primary_low_support_ratio_ = low_support_ratio;
      latest_neural_primary_sample_count_ = response.distances.size();
    }

    RCLCPP_INFO_THROTTLE(node_->get_logger(),
                         *node_->get_clock(),
                         2000,
                         "Neural shadow query success. traj_id=%d points=%zu obs_source=%s service_latency=%.2fms roundtrip=%.2fms min_clearance=%.3f mean_clearance=%.3f min_support=%.3f mean_support=%.3f low_support_ratio=%.3f mean_grad_norm=%.3f successes=%zu timeouts=%zu failures=%zu",
                         traj_id,
                         response.distances.size(),
                         response.observation_source.c_str(),
                         static_cast<double>(response.latency_ms),
                         roundtrip_ms,
                         min_clearance,
                         mean_clearance,
                         min_support,
                         mean_support,
                         low_support_ratio,
                         mean_grad_norm,
                         neural_query_shadow_success_count_,
                         neural_query_shadow_timeout_count_,
                         neural_query_shadow_failure_count_);
  }

  bool EGOReplanFSM::evaluateClassicShadowAsNeuralOracle(const std::vector<Eigen::Vector3d> &query_points,
                                                         const std::vector<int> &control_point_indices,
                                                         int traj_id,
                                                         const std::string &source_tag)
  {
    if (!planner_manager_)
    {
      return false;
    }

    const rclcpp::Time eval_start = rclcpp::Clock().now();
    std::vector<Eigen::Vector3d> gradients;
    std::vector<double> clearances;
    std::vector<double> supports;
    planner_manager_->evaluateClassicalFieldAtQueryPoints(
        query_points,
        gradients,
        clearances,
        supports);

    learning_frontend::srv::BatchDistanceFieldQuery::Response response;
    response.success =
        gradients.size() == query_points.size() &&
        clearances.size() == query_points.size() &&
        supports.size() == query_points.size();
    response.message = response.success ? "classic_shadow_oracle" : "classic_shadow_size_mismatch";
    response.observation_source = "classic_shadow";
    response.latency_ms = static_cast<float>((rclcpp::Clock().now() - eval_start).seconds() * 1000.0);

    if (!response.success)
    {
      ++neural_query_shadow_failure_count_;
      RCLCPP_WARN(node_->get_logger(),
                  "Classic shadow oracle failed. traj_id=%d query_points=%zu gradients=%zu clearances=%zu supports=%zu failures=%zu",
                  traj_id,
                  query_points.size(),
                  gradients.size(),
                  clearances.size(),
                  supports.size(),
                  neural_query_shadow_failure_count_);
      return false;
    }

    response.distances.reserve(query_points.size());
    response.gradients_world.reserve(query_points.size());
    response.supports.reserve(query_points.size());
    for (size_t i = 0; i < query_points.size(); ++i)
    {
      response.distances.push_back(static_cast<float>(clearances[i]));
      geometry_msgs::msg::Vector3 gradient_msg;
      gradient_msg.x = gradients[i].x();
      gradient_msg.y = gradients[i].y();
      gradient_msg.z = gradients[i].z();
      response.gradients_world.push_back(gradient_msg);
      response.supports.push_back(static_cast<float>(supports[i]));
    }

    ++neural_query_shadow_request_count_;
    ++neural_query_shadow_success_count_;
    if ((use_neural_direct_query_guidance_ || use_neural_primary_) &&
        response.distances.size() == control_point_indices.size())
    {
      cacheDirectQueryGuidanceSamples(
          response,
          query_points,
          control_point_indices,
          traj_id,
          source_tag);
    }

    ingestDistanceFieldQueryResponse(
        response,
        traj_id,
        static_cast<double>(response.latency_ms));
    return true;
  }

  bool EGOReplanFSM::requestNeuralPrimarySeedSamples()
  {
    if (!use_neural_primary_ || !have_odom_ ||
        (!use_classic_shadow_as_neural_oracle_ && !neural_query_shadow_client_))
    {
      return false;
    }
    if (!use_classic_shadow_as_neural_oracle_)
    {
      pollNeuralQueryShadow();
      if (neural_query_shadow_pending_)
      {
        return false;
      }
    }

    std::vector<Eigen::Vector3d> query_points;
    std::vector<int> control_point_indices;
    const Eigen::Vector3d delta = local_target_pt_ - start_pt_;
    const double line_length = delta.norm();
    const Eigen::Matrix3d body_rotation = odom_orient_.normalized().toRotationMatrix();
    Eigen::Vector3d forward = body_rotation.col(0);
    if (line_length > 1.0e-6)
    {
      forward = delta / line_length;
    }
    Eigen::Vector3d lateral = forward.cross(Eigen::Vector3d::UnitZ());
    if (lateral.norm() <= 1.0e-6)
    {
      lateral = body_rotation.col(1);
    }
    else
    {
      lateral.normalize();
    }
    Eigen::Vector3d vertical = forward.cross(lateral);
    if (vertical.norm() <= 1.0e-6)
    {
      vertical = body_rotation.col(2);
    }
    else
    {
      vertical.normalize();
    }

    const double envelope_radius = std::max(0.0, neural_direct_query_envelope_radius_);
    const double ctrl_pt_dist = std::max(0.15, planner_manager_->pp_.ctrl_pt_dist);
    const double anchor_spacing = std::max(0.18, ctrl_pt_dist);
    const int max_query_points =
        neural_direct_query_max_query_points_ > 0 ? neural_direct_query_max_query_points_ : 64;
    query_points.reserve(static_cast<size_t>(max_query_points));
    control_point_indices.reserve(static_cast<size_t>(max_query_points));

    auto estimate_control_point_index = [&](double distance_along_forward)
    {
      if (ctrl_pt_dist <= 1.0e-6)
      {
        return -1;
      }
      return std::max(0, static_cast<int>(std::lround(std::max(0.0, distance_along_forward) / ctrl_pt_dist)));
    };

    auto append_query_point = [&](const Eigen::Vector3d &point, int control_point_index)
    {
      if (query_points.size() >= static_cast<size_t>(max_query_points))
      {
        return false;
      }
      for (size_t i = 0; i < query_points.size(); ++i)
      {
        if ((query_points[i] - point).norm() < 0.06)
        {
          if (control_point_indices[i] < 0 && control_point_index >= 0)
          {
            control_point_indices[i] = control_point_index;
          }
          return false;
        }
      }
      query_points.push_back(point);
      control_point_indices.push_back(control_point_index);
      return true;
    };

    auto append_cross_section = [&](const Eigen::Vector3d &anchor_point,
                                    int control_point_index,
                                    double radius_scale,
                                    bool include_vertical)
    {
      append_query_point(anchor_point, control_point_index);
      const double radius = radius_scale * envelope_radius;
      if (radius > 1.0e-3)
      {
        append_query_point(anchor_point + radius * lateral, control_point_index);
        append_query_point(anchor_point - radius * lateral, control_point_index);
        if (include_vertical)
        {
          append_query_point(anchor_point + radius * vertical, control_point_index);
          append_query_point(anchor_point - radius * vertical, control_point_index);
        }
      }
    };

    const int launch_control_points =
        std::max(4, static_cast<int>(std::ceil(std::max(0.9, 2.5 * ctrl_pt_dist) / ctrl_pt_dist)));
    int launch_query_count = 0;
    for (int cp_idx = 0; cp_idx < launch_control_points; ++cp_idx)
    {
      const double distance_along = std::min(line_length, static_cast<double>(cp_idx) * ctrl_pt_dist);
      const Eigen::Vector3d anchor_point = start_pt_ + distance_along * forward;
      append_cross_section(anchor_point, cp_idx, cp_idx <= 1 ? 1.0 : 0.75, true);
      ++launch_query_count;

      if (cp_idx < 2)
      {
        const double mid_distance = std::min(line_length, (static_cast<double>(cp_idx) + 0.5) * ctrl_pt_dist);
        const Eigen::Vector3d mid_anchor = start_pt_ + mid_distance * forward;
        append_cross_section(mid_anchor, cp_idx, 0.55, false);
      }
      if (query_points.size() >= static_cast<size_t>(max_query_points))
      {
        break;
      }
    }

    const double launch_horizon = std::min(line_length, static_cast<double>(launch_control_points) * ctrl_pt_dist);
    int corridor_anchor_count = 0;
    for (double distance_along = launch_horizon; distance_along <= line_length + 1.0e-6; distance_along += anchor_spacing)
    {
      const Eigen::Vector3d anchor_point = start_pt_ + std::min(distance_along, line_length) * forward;
      const int cp_idx = estimate_control_point_index(distance_along);
      const bool keep_cross_section =
          envelope_radius > 1.0e-3 &&
          query_points.size() + 4 <= static_cast<size_t>(max_query_points) &&
          corridor_anchor_count < 2;
      append_cross_section(anchor_point, cp_idx, keep_cross_section ? 0.7 : 0.0, keep_cross_section);
      ++corridor_anchor_count;
      if (query_points.size() >= static_cast<size_t>(max_query_points))
      {
        break;
      }
    }

    append_cross_section(local_target_pt_, estimate_control_point_index(line_length), 0.0, false);

    if (query_points.empty())
    {
      return false;
    }

    if (publish_classic_field_samples_)
    {
      publishClassicFieldSamplesForQueryPoints(query_points, control_point_indices);
    }

    if (use_classic_shadow_as_neural_oracle_)
    {
      return evaluateClassicShadowAsNeuralOracle(
          query_points,
          control_point_indices,
          -1,
          "classic_shadow_seed");
    }

    if (!neural_query_shadow_client_->service_is_ready())
    {
      RCLCPP_WARN_THROTTLE(node_->get_logger(),
                           *node_->get_clock(),
                           1000,
                           "Neural-primary seed query waiting for query_distance_field service.");
      return false;
    }

    auto request = std::make_shared<learning_frontend::srv::BatchDistanceFieldQuery::Request>();
    request->query_points_world.reserve(query_points.size());
    for (const auto &query_point : query_points)
    {
      geometry_msgs::msg::Point point_msg;
      point_msg.x = query_point.x();
      point_msg.y = query_point.y();
      point_msg.z = query_point.z();
      request->query_points_world.push_back(point_msg);
    }

    neural_query_shadow_pending_ = true;
    neural_query_shadow_request_time_ = rclcpp::Clock().now();
    neural_query_shadow_pending_points_ = request->query_points_world.size();
    neural_query_shadow_pending_traj_id_ = -1;
    neural_query_shadow_pending_query_points_ = query_points;
    neural_query_shadow_pending_control_point_indices_ = control_point_indices;
    neural_query_shadow_future_ = neural_query_shadow_client_->async_send_request(request);
    ++neural_query_shadow_request_count_;

    RCLCPP_INFO_THROTTLE(node_->get_logger(),
                         *node_->get_clock(),
                         1000,
                         "Dispatched neural-primary seed query. points=%zu launch_cp=%d requests=%zu",
                         neural_query_shadow_pending_points_,
                         launch_query_count,
                         neural_query_shadow_request_count_);
    return true;
  }

  void EGOReplanFSM::pollNeuralQueryShadow()
  {
    if (use_classic_shadow_as_neural_oracle_)
    {
      return;
    }

    if (!(use_neural_query_shadow_ || use_neural_direct_query_guidance_ || use_neural_primary_) || !neural_query_shadow_pending_)
    {
      return;
    }

    rclcpp::Time now = rclcpp::Clock().now();
    if ((now - neural_query_shadow_request_time_).seconds() > neural_query_shadow_timeout_)
    {
      if (neural_query_shadow_future_.has_value())
      {
        neural_query_shadow_client_->remove_pending_request(*neural_query_shadow_future_);
      }
      neural_query_shadow_pending_ = false;
      neural_query_shadow_future_.reset();
      neural_query_shadow_pending_query_points_.clear();
      neural_query_shadow_pending_control_point_indices_.clear();
      ++neural_query_shadow_timeout_count_;
      RCLCPP_WARN(node_->get_logger(),
                  "Neural shadow query timed out. traj_id=%d points=%zu timeout=%.3fs successes=%zu timeouts=%zu failures=%zu",
                  neural_query_shadow_pending_traj_id_,
                  neural_query_shadow_pending_points_,
                  neural_query_shadow_timeout_,
                  neural_query_shadow_success_count_,
                  neural_query_shadow_timeout_count_,
                  neural_query_shadow_failure_count_);
      return;
    }

    if (!neural_query_shadow_future_.has_value() ||
        neural_query_shadow_future_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
      return;
    }

    auto response = neural_query_shadow_future_->future.get();
    neural_query_shadow_pending_ = false;
    neural_query_shadow_future_.reset();
    double roundtrip_ms = (rclcpp::Clock().now() - neural_query_shadow_request_time_).seconds() * 1000.0;

    if (!response)
    {
      ++neural_query_shadow_failure_count_;
      neural_query_shadow_pending_query_points_.clear();
      neural_query_shadow_pending_control_point_indices_.clear();
      RCLCPP_WARN(node_->get_logger(),
                  "Neural shadow query returned an empty response. traj_id=%d failures=%zu",
                  neural_query_shadow_pending_traj_id_,
                  neural_query_shadow_failure_count_);
      return;
    }

    if (!response->success)
    {
      ++neural_query_shadow_failure_count_;
      neural_query_shadow_pending_query_points_.clear();
      neural_query_shadow_pending_control_point_indices_.clear();
      RCLCPP_WARN(node_->get_logger(),
                  "Neural shadow query failed. traj_id=%d message=%s failures=%zu",
                  neural_query_shadow_pending_traj_id_,
                  response->message.c_str(),
                  neural_query_shadow_failure_count_);
      return;
    }

    if (response->distances.size() != response->gradients_world.size())
    {
      ++neural_query_shadow_failure_count_;
      neural_query_shadow_pending_query_points_.clear();
      neural_query_shadow_pending_control_point_indices_.clear();
      RCLCPP_WARN(node_->get_logger(),
                  "Neural shadow query size mismatch. traj_id=%d distances=%zu gradients=%zu failures=%zu",
                  neural_query_shadow_pending_traj_id_,
                  response->distances.size(),
                  response->gradients_world.size(),
                  neural_query_shadow_failure_count_);
      return;
    }

    if ((use_neural_direct_query_guidance_ || use_neural_primary_) &&
        response->distances.size() == neural_query_shadow_pending_query_points_.size() &&
        response->distances.size() == neural_query_shadow_pending_control_point_indices_.size())
    {
      cacheDirectQueryGuidanceSamples(
          *response,
          neural_query_shadow_pending_query_points_,
          neural_query_shadow_pending_control_point_indices_,
          neural_query_shadow_pending_traj_id_,
          "shadow_query");
    }

    ++neural_query_shadow_success_count_;
    const int traj_id = neural_query_shadow_pending_traj_id_;
    neural_query_shadow_pending_query_points_.clear();
    neural_query_shadow_pending_control_point_indices_.clear();
    ingestDistanceFieldQueryResponse(*response, traj_id, roundtrip_ms);
  }

  void EGOReplanFSM::dispatchNeuralQueryShadow(LocalTrajData &traj_data)
  {
    if (!(use_neural_query_shadow_ || use_neural_direct_query_guidance_ || use_neural_primary_) ||
        (!use_classic_shadow_as_neural_oracle_ && !neural_query_shadow_client_))
    {
      return;
    }

    if (!use_classic_shadow_as_neural_oracle_)
    {
      pollNeuralQueryShadow();
      if (neural_query_shadow_pending_)
      {
        return;
      }

      if (!neural_query_shadow_client_->service_is_ready())
      {
        RCLCPP_WARN_THROTTLE(node_->get_logger(),
                             *node_->get_clock(),
                             3000,
                             "Neural shadow query service is not ready.");
        return;
      }
    }

    const Eigen::MatrixXd pos_pts = traj_data.position_traj_.getControlPoint();
    if (pos_pts.cols() <= 0)
    {
      return;
    }

    constexpr int spline_order = 3;
    int start_idx = 0;
    int end_idx = static_cast<int>(pos_pts.cols());
    if (pos_pts.cols() > 2 * spline_order)
    {
      start_idx = spline_order;
      end_idx = static_cast<int>(pos_pts.cols()) - spline_order;
    }
    if (end_idx <= start_idx)
    {
      return;
    }

    auto request = std::make_shared<learning_frontend::srv::BatchDistanceFieldQuery::Request>();
    neural_query_shadow_pending_query_points_.clear();
    neural_query_shadow_pending_control_point_indices_.clear();

    if (use_neural_direct_query_guidance_ || use_neural_primary_)
    {
      const double duration =
          traj_data.duration_ > 1.0e-6 ? traj_data.duration_ : traj_data.position_traj_.getTimeSum();
      if (duration <= 1.0e-6)
      {
        return;
      }

      const double sample_dt = std::max(0.02, neural_direct_query_sample_dt_);
      const double envelope_radius = std::max(0.0, neural_direct_query_envelope_radius_);
      const int points_per_anchor = envelope_radius > 1.0e-3 ? 5 : 1;
      int anchor_count = std::max(2, static_cast<int>(std::ceil(duration / sample_dt)) + 1);
      const size_t query_budget = neural_direct_query_max_query_points_ > 0
                                      ? static_cast<size_t>(neural_direct_query_max_query_points_)
                                      : std::numeric_limits<size_t>::max();
      if (neural_direct_query_max_query_points_ > 0)
      {
        int max_anchor_count = std::max(1, neural_direct_query_max_query_points_ / points_per_anchor);
        anchor_count = std::min(anchor_count, max_anchor_count);
      }

      const size_t reserved_query_points = static_cast<size_t>(anchor_count * points_per_anchor);
      request->query_points_world.reserve(reserved_query_points);
      neural_query_shadow_pending_query_points_.reserve(reserved_query_points);
      neural_query_shadow_pending_control_point_indices_.reserve(reserved_query_points);

      const Eigen::Matrix3d body_rotation = odom_orient_.normalized().toRotationMatrix();
      const Eigen::Vector3d fallback_forward = body_rotation.col(0);
      const Eigen::Vector3d fallback_lateral = body_rotation.col(1);
      const Eigen::Vector3d fallback_vertical = body_rotation.col(2);
      const Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
      auto append_query_sample = [&](const Eigen::Vector3d &query_point, const int control_point_index)
      {
        if (request->query_points_world.size() >= query_budget)
        {
          return;
        }
        geometry_msgs::msg::Point point;
        point.x = query_point.x();
        point.y = query_point.y();
        point.z = query_point.z();
        request->query_points_world.push_back(point);
        neural_query_shadow_pending_query_points_.push_back(query_point);
        neural_query_shadow_pending_control_point_indices_.push_back(control_point_index);
      };

      for (int sample_idx = 0; sample_idx < anchor_count; ++sample_idx)
      {
        const double alpha = anchor_count > 1
                                 ? static_cast<double>(sample_idx) / static_cast<double>(anchor_count - 1)
                                 : 0.0;
        const double sample_t = std::min(duration, duration * alpha);
        const Eigen::Vector3d query_point = traj_data.position_traj_.evaluateDeBoorT(sample_t);

        int nearest_control_point_index = 0;
        double nearest_control_point_dist = std::numeric_limits<double>::infinity();
        for (int idx = start_idx; idx < end_idx; ++idx)
        {
          const double dist = (query_point - pos_pts.col(idx)).squaredNorm();
          if (dist < nearest_control_point_dist)
          {
            nearest_control_point_dist = dist;
            nearest_control_point_index = idx - start_idx;
          }
        }

        append_query_sample(query_point, nearest_control_point_index);
        if (envelope_radius <= 1.0e-3)
        {
          continue;
        }

        Eigen::Vector3d tangent = traj_data.velocity_traj_.evaluateDeBoorT(sample_t);
        if (!tangent.allFinite() || tangent.norm() < 1.0e-3)
        {
          const double t_prev = std::max(0.0, sample_t - sample_dt);
          const double t_next = std::min(duration, sample_t + sample_dt);
          if (t_next > t_prev + 1.0e-4)
          {
            tangent = traj_data.position_traj_.evaluateDeBoorT(t_next) -
                      traj_data.position_traj_.evaluateDeBoorT(t_prev);
          }
        }
        if (!tangent.allFinite() || tangent.norm() < 1.0e-3)
        {
          tangent = fallback_forward;
        }
        tangent.normalize();

        Eigen::Vector3d lateral = tangent.cross(world_up);
        if (!lateral.allFinite() || lateral.norm() < 1.0e-3)
        {
          lateral = fallback_lateral;
        }
        if (!lateral.allFinite() || lateral.norm() < 1.0e-3)
        {
          lateral = Eigen::Vector3d::UnitY();
        }
        lateral.normalize();

        Eigen::Vector3d vertical = lateral.cross(tangent);
        if (!vertical.allFinite() || vertical.norm() < 1.0e-3)
        {
          vertical = fallback_vertical;
        }
        if (!vertical.allFinite() || vertical.norm() < 1.0e-3)
        {
          vertical = Eigen::Vector3d::UnitZ();
        }
        vertical.normalize();

        append_query_sample(query_point + lateral * envelope_radius, nearest_control_point_index);
        append_query_sample(query_point - lateral * envelope_radius, nearest_control_point_index);
        append_query_sample(query_point + vertical * envelope_radius, nearest_control_point_index);
        append_query_sample(query_point - vertical * envelope_radius, nearest_control_point_index);
      }
    }
    else
    {
      request->query_points_world.reserve(static_cast<size_t>(end_idx - start_idx));
      neural_query_shadow_pending_query_points_.reserve(static_cast<size_t>(end_idx - start_idx));
      neural_query_shadow_pending_control_point_indices_.reserve(static_cast<size_t>(end_idx - start_idx));
      for (int idx = start_idx; idx < end_idx; ++idx)
      {
        geometry_msgs::msg::Point point;
        point.x = pos_pts(0, idx);
        point.y = pos_pts(1, idx);
        point.z = pos_pts(2, idx);
        request->query_points_world.push_back(point);
        neural_query_shadow_pending_query_points_.emplace_back(point.x, point.y, point.z);
        neural_query_shadow_pending_control_point_indices_.push_back(idx - start_idx);
      }
    }

    if (request->query_points_world.empty())
    {
      return;
    }

    if (use_classic_shadow_as_neural_oracle_)
    {
      latest_neural_query_shadow_dispatch_stamp_ = rclcpp::Clock().now();
      latest_neural_query_shadow_dispatch_traj_id_ = traj_data.traj_id_;
      evaluateClassicShadowAsNeuralOracle(
          neural_query_shadow_pending_query_points_,
          neural_query_shadow_pending_control_point_indices_,
          traj_data.traj_id_,
          "classic_shadow_query");
      neural_query_shadow_pending_query_points_.clear();
      neural_query_shadow_pending_control_point_indices_.clear();
      return;
    }

    neural_query_shadow_future_ = neural_query_shadow_client_->async_send_request(request);
    neural_query_shadow_request_time_ = rclcpp::Clock().now();
    latest_neural_query_shadow_dispatch_stamp_ = neural_query_shadow_request_time_;
    neural_query_shadow_pending_ = true;
    neural_query_shadow_pending_points_ = request->query_points_world.size();
    neural_query_shadow_pending_traj_id_ = traj_data.traj_id_;
    latest_neural_query_shadow_dispatch_traj_id_ = traj_data.traj_id_;
    ++neural_query_shadow_request_count_;
  }

  void EGOReplanFSM::BroadcastBsplineCallback(const std::shared_ptr<const traj_utils::msg::Bspline> &msg)
  {
    size_t id = msg->drone_id;
    if ((int)id == planner_manager_->pp_.drone_id)
      return;

    // if (abs((ros::Time::now() - msg->start_time).toSec()) > 0.25)
    rclcpp::Clock clock(RCL_SYSTEM_TIME);  // 确保使用当前节点的时间源
    auto msg_time = rclcpp::Time(msg->start_time, clock.get_clock_type());
    // RCLCPP_INFO(node_->get_logger(), "Clock type: %d", rclcpp::Clock().now().get_clock_type());
    // RCLCPP_INFO(node_->get_logger(), "Start time clock type: %d", rclcpp::Time(msg->start_time).get_clock_type());
    // RCLCPP_INFO(node_->get_logger(), "msg_time: %d", msg_time.get_clock_type());
    if (abs((rclcpp::Clock().now() - msg_time).seconds()) > 0.25)
    {
      // ROS_ERROR("Time difference is too large! Local - Remote Agent %d = %fs", msg->drone_id, (ros::Time::now() - msg->start_time).toSec());
      RCLCPP_ERROR(node_->get_logger(), "Time difference is too large! Local - Remote Agent %d = %fs",
                   msg->drone_id, (rclcpp::Clock().now() - msg_time).seconds());
      return;
    }

    // 路径缓冲区初始化
    if (planner_manager_->swarm_trajs_buf_.size() <= id)
    {
      for (size_t i = planner_manager_->swarm_trajs_buf_.size(); i <= id; i++)
      {
        OneTrajDataOfSwarm blank;
        blank.drone_id = -1;
        planner_manager_->swarm_trajs_buf_.push_back(blank);
      }
    }

    /* Test distance to the agent */
    Eigen::Vector3d cp0(msg->pos_pts[0].x, msg->pos_pts[0].y, msg->pos_pts[0].z);
    Eigen::Vector3d cp1(msg->pos_pts[1].x, msg->pos_pts[1].y, msg->pos_pts[1].z);
    Eigen::Vector3d cp2(msg->pos_pts[2].x, msg->pos_pts[2].y, msg->pos_pts[2].z);
    Eigen::Vector3d swarm_start_pt = (cp0 + 4 * cp1 + cp2) / 6;
    if ((swarm_start_pt - odom_pos_).norm() > planning_horizen_ * 4.0f / 3.0f)
    {
      planner_manager_->swarm_trajs_buf_[id].drone_id = -1;
      return; // if the current drone is too far to the received agent.
    }

    /* Store data */
    Eigen::MatrixXd pos_pts(3, msg->pos_pts.size());
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t j = 0; j < msg->knots.size(); ++j)
    {
      knots(j) = msg->knots[j];
    }
    for (size_t j = 0; j < msg->pos_pts.size(); ++j)
    {
      pos_pts(0, j) = msg->pos_pts[j].x;
      pos_pts(1, j) = msg->pos_pts[j].y;
      pos_pts(2, j) = msg->pos_pts[j].z;
    }

    planner_manager_->swarm_trajs_buf_[id].drone_id = id;

    // 计算路径持续时间
    if (msg->order % 2)
    {
      double cutback = (double)msg->order / 2 + 1.5;
      planner_manager_->swarm_trajs_buf_[id].duration_ = msg->knots[msg->knots.size() - ceil(cutback)];
    }
    else
    {
      double cutback = (double)msg->order / 2 + 1.5;
      planner_manager_->swarm_trajs_buf_[id].duration_ = (msg->knots[msg->knots.size() - floor(cutback)] + msg->knots[msg->knots.size() - ceil(cutback)]) / 2;
    }

    // 生成bspline并存储
    UniformBspline pos_traj(pos_pts, msg->order, msg->knots[1] - msg->knots[0]);
    pos_traj.setKnot(knots);
    planner_manager_->swarm_trajs_buf_[id].position_traj_ = pos_traj;

    planner_manager_->swarm_trajs_buf_[id].start_pos_ = planner_manager_->swarm_trajs_buf_[id].position_traj_.evaluateDeBoorT(0);

    planner_manager_->swarm_trajs_buf_[id].start_time_ = msg->start_time;

    /* Check Collision */
    if (planner_manager_->checkCollision(id))
    {
      changeFSMExecState(REPLAN_TRAJ, "TRAJ_CHECK");
    }
  }

  void EGOReplanFSM::swarmTrajsCallback(const std::shared_ptr<const traj_utils::msg::MultiBsplines> &msg)
  {

    multi_bspline_msgs_buf_.traj.clear();
    multi_bspline_msgs_buf_ = *msg;

    if (!have_odom_)
    {
      RCLCPP_ERROR(node_->get_logger(), "swarmTrajsCallback(): no odom!, return.");
      return;
    }

    if ((int)msg->traj.size() != msg->drone_id_from + 1) // drone_id must start from 0
    {
      RCLCPP_ERROR(node_->get_logger(), "Wrong trajectory size!msg->traj.size()=%d, msg->drone_id_from+1=%d", (int)msg->traj.size(), msg->drone_id_from + 1);
      return;
    }

    if (msg->traj[0].order != 3) // only support B-spline order equals 3.
    {
      RCLCPP_ERROR(node_->get_logger(), "Only support B-spline order equals 3.");
      return;
    }

    // Step 1. receive the trajectories
    planner_manager_->swarm_trajs_buf_.clear();
    planner_manager_->swarm_trajs_buf_.resize(msg->traj.size());

    // 处理每条路径
    for (size_t i = 0; i < msg->traj.size(); i++)
    {

      Eigen::Vector3d cp0(msg->traj[i].pos_pts[0].x, msg->traj[i].pos_pts[0].y, msg->traj[i].pos_pts[0].z);
      Eigen::Vector3d cp1(msg->traj[i].pos_pts[1].x, msg->traj[i].pos_pts[1].y, msg->traj[i].pos_pts[1].z);
      Eigen::Vector3d cp2(msg->traj[i].pos_pts[2].x, msg->traj[i].pos_pts[2].y, msg->traj[i].pos_pts[2].z);
      Eigen::Vector3d swarm_start_pt = (cp0 + 4 * cp1 + cp2) / 6;
      if ((swarm_start_pt - odom_pos_).norm() > planning_horizen_ * 4.0f / 3.0f)
      {
        planner_manager_->swarm_trajs_buf_[i].drone_id = -1;
        continue;
      }

      // 存储路径控制点和节点
      Eigen::MatrixXd pos_pts(3, msg->traj[i].pos_pts.size());
      Eigen::VectorXd knots(msg->traj[i].knots.size());
      for (size_t j = 0; j < msg->traj[i].knots.size(); ++j)
      {
        knots(j) = msg->traj[i].knots[j];
      }
      for (size_t j = 0; j < msg->traj[i].pos_pts.size(); ++j)
      {
        pos_pts(0, j) = msg->traj[i].pos_pts[j].x;
        pos_pts(1, j) = msg->traj[i].pos_pts[j].y;
        pos_pts(2, j) = msg->traj[i].pos_pts[j].z;
      }

      planner_manager_->swarm_trajs_buf_[i].drone_id = i;

      // 计算路径持续时间
      if (msg->traj[i].order % 2)
      {
        double cutback = (double)msg->traj[i].order / 2 + 1.5;
        planner_manager_->swarm_trajs_buf_[i].duration_ = msg->traj[i].knots[msg->traj[i].knots.size() - ceil(cutback)];
      }
      else
      {
        double cutback = (double)msg->traj[i].order / 2 + 1.5;
        planner_manager_->swarm_trajs_buf_[i].duration_ = (msg->traj[i].knots[msg->traj[i].knots.size() - floor(cutback)] + msg->traj[i].knots[msg->traj[i].knots.size() - ceil(cutback)]) / 2;
      }

      // planner_manager_->swarm_trajs_buf_[i].position_traj_ =
      UniformBspline pos_traj(pos_pts, msg->traj[i].order, msg->traj[i].knots[1] - msg->traj[i].knots[0]);
      pos_traj.setKnot(knots);
      planner_manager_->swarm_trajs_buf_[i].position_traj_ = pos_traj;

      planner_manager_->swarm_trajs_buf_[i].start_pos_ = planner_manager_->swarm_trajs_buf_[i].position_traj_.evaluateDeBoorT(0);

      planner_manager_->swarm_trajs_buf_[i].start_time_ = msg->traj[i].start_time;
    }

    have_recv_pre_agent_ = true;
  }

  void EGOReplanFSM::changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call)
  {

    if (new_state == exec_state_)
      continously_called_times_++;
    else
      continously_called_times_ = 1;

    static string state_str[8] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP", "SEQUENTIAL_START"};
    int pre_s = int(exec_state_);
    exec_state_ = new_state;
    cout << "[" + pos_call + "]: from " + state_str[pre_s] + " to " + state_str[int(new_state)] << endl;
  }

  std::pair<int, EGOReplanFSM::FSM_EXEC_STATE> EGOReplanFSM::timesOfConsecutiveStateCalls()
  {
    return std::pair<int, FSM_EXEC_STATE>(continously_called_times_, exec_state_);
  }

  void EGOReplanFSM::printFSMExecState()
  {
    static string state_str[8] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP", "SEQUENTIAL_START"};

    cout << "[FSM]: state: " + state_str[int(exec_state_)] << endl;
  }

  void EGOReplanFSM::execFSMCallback()
  {
    exec_timer_->cancel(); // To avoid blockage
    pollNeuralQueryShadow();

    static int fsm_num = 0;
    fsm_num++;
    if (fsm_num == 100)
    {
      printFSMExecState();
      if (!have_odom_)
        cout << "no odom." << endl;
      if (!have_target_)
        cout << "wait for goal or trigger." << endl;
      fsm_num = 0;
    }

    switch (exec_state_)
    {
    case INIT:
    {
      if (!have_odom_)
      {
        goto force_return;
      }
      changeFSMExecState(WAIT_TARGET, "FSM");
      break;
    }

    case WAIT_TARGET:
    {
      if (!have_target_ || !have_trigger_)
        goto force_return;
      else
      {
        changeFSMExecState(SEQUENTIAL_START, "FSM");
      }
      break;
    }

    case SEQUENTIAL_START: // for swarm
    {
      if (planner_manager_->pp_.drone_id <= 0 || (planner_manager_->pp_.drone_id >= 1 && have_recv_pre_agent_))
      {
        if (have_odom_ && have_target_ && have_trigger_)
        {
          bool success = planFromGlobalTraj(10); // zx-todo
          if (success)
          {
            changeFSMExecState(EXEC_TRAJ, "FSM");

            publishSwarmTrajs(true);
          }
          else
          {
            RCLCPP_ERROR(node_->get_logger(), "Failed to generate the first trajectory!!!");
            changeFSMExecState(SEQUENTIAL_START, "FSM");
          }
        }
        else
        {
          RCLCPP_ERROR(node_->get_logger(), "No odom or no target! have_odom_=%d, have_target_=%d", have_odom_, have_target_);
        }
      }

      break;
    }

    case GEN_NEW_TRAJ:
    {

      bool success = planFromGlobalTraj(10); // zx-todo
      if (success)
      {
        changeFSMExecState(EXEC_TRAJ, "FSM");
        flag_escape_emergency_ = true;
        publishSwarmTrajs(false);
      }
      else
      {
        if (use_neural_primary_ && neural_primary_waiting_for_seed_samples_)
        {
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
          break;
        }
        if (use_neural_primary_ &&
            timesOfConsecutiveStateCalls().first >= std::max(1, neural_max_consecutive_plan_failures_))
        {
          RCLCPP_WARN(node_->get_logger(),
                      "Neural-primary failed to generate an initial plan %d times in a row. Hovering in place.",
                      timesOfConsecutiveStateCalls().first);
          enable_fail_safe_ = false;
          changeFSMExecState(EMERGENCY_STOP, "NEURAL_PRIMARY");
        }
        else
        {
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
        }
      }
      break;
    }

    case REPLAN_TRAJ:
    {

      if (planFromCurrentTraj(1))
      {
        changeFSMExecState(EXEC_TRAJ, "FSM");
        publishSwarmTrajs(false);
      }
      else
      {
        if (use_neural_primary_ && neural_primary_waiting_for_seed_samples_)
        {
          changeFSMExecState(REPLAN_TRAJ, "FSM");
          break;
        }
        if (use_neural_primary_ &&
            timesOfConsecutiveStateCalls().first >= std::max(1, neural_max_consecutive_plan_failures_))
        {
          RCLCPP_WARN(node_->get_logger(),
                      "Neural-primary replanning failed %d times consecutively. Hovering in place.",
                      timesOfConsecutiveStateCalls().first);
          enable_fail_safe_ = false;
          changeFSMExecState(EMERGENCY_STOP, "NEURAL_PRIMARY");
        }
        else
        {
          changeFSMExecState(REPLAN_TRAJ, "FSM");
        }
      }

      break;
    }

    case EXEC_TRAJ:
    {
      /* determine if need to replan */
      LocalTrajData *info = &planner_manager_->local_data_;
      rclcpp::Time time_now = rclcpp::Clock().now();
      double t_cur = (time_now - info->start_time_).seconds();
      t_cur = std::min(info->duration_, t_cur);

      Eigen::Vector3d pos = info->position_traj_.evaluateDeBoorT(t_cur);

      /* && (end_pt_ - pos).norm() < 0.5 */
      if ((target_type_ == TARGET_TYPE::PRESET_TARGET) &&
          (wp_id_ < waypoint_num_ - 1) &&
          (end_pt_ - pos).norm() < no_replan_thresh_)
      {
        wp_id_++;
        planNextWaypoint(wps_[wp_id_]);
      }
      else if ((local_target_pt_ - end_pt_).norm() < 1e-3) // close to the global target
      {
        if (t_cur > info->duration_ - 1e-2)
        {
          have_target_ = false;
          have_trigger_ = false;

          if (target_type_ == TARGET_TYPE::PRESET_TARGET)
          {
            wp_id_ = 0;
            planNextWaypoint(wps_[wp_id_]);
          }

          changeFSMExecState(WAIT_TARGET, "FSM");
          goto force_return;
        }
        else if ((end_pt_ - pos).norm() > no_replan_thresh_ && t_cur > replan_thresh_)
        {
          changeFSMExecState(REPLAN_TRAJ, "FSM");
        }
      }
      else if (t_cur > replan_thresh_)
      {
        changeFSMExecState(REPLAN_TRAJ, "FSM");
      }

      break;
    }

    case EMERGENCY_STOP:
    {

      if (flag_escape_emergency_) // Avoiding repeated calls
      {
        callEmergencyStop(odom_pos_);
      }
      else
      {
        if (enable_fail_safe_ && odom_vel_.norm() < 0.1)
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }

      flag_escape_emergency_ = false;
      break;
    }
    }

    data_disp_.header.stamp = rclcpp::Clock().now();
    data_disp_pub_->publish(data_disp_);

  force_return:;
    // exec_timer_.start();
    if (exec_timer_ && exec_timer_->is_canceled())
    {
      // 取消状态下无需重新创建，可以复用现有计时器
      exec_timer_->reset();
    }
  }

  bool EGOReplanFSM::planFromGlobalTraj(const int trial_times /*=1*/) // zx-todo
  {
    start_pt_ = odom_pos_;
    start_vel_ = odom_vel_;
    start_acc_.setZero();

    bool flag_random_poly_init;
    if (timesOfConsecutiveStateCalls().first == 1)
      flag_random_poly_init = false;
    else
      flag_random_poly_init = true;

    for (int i = 0; i < trial_times; i++)
    {
      if (callReboundReplan(true, flag_random_poly_init))
      {
        return true;
      }
    }
    return false;
  }

  bool EGOReplanFSM::planFromCurrentTraj(const int trial_times /*=1*/)
  {

    LocalTrajData *info = &planner_manager_->local_data_;
    // ros::Time time_now = ros::Time::now();
    auto time_now = rclcpp::Clock().now();
    // double t_cur = (time_now - info->start_time_).toSec();
    double t_cur = (time_now - info->start_time_).seconds();

    start_pt_ = info->position_traj_.evaluateDeBoorT(t_cur);
    start_vel_ = info->velocity_traj_.evaluateDeBoorT(t_cur);
    start_acc_ = info->acceleration_traj_.evaluateDeBoorT(t_cur);

    bool success = callReboundReplan(false, false);

    if (!success)
    {
      success = callReboundReplan(true, false);
      if (!success)
      {
        for (int i = 0; i < trial_times; i++)
        {
          success = callReboundReplan(true, true);
          if (success)
            break;
        }
        if (!success)
        {
          return false;
        }
      }
    }

    return true;
  }

  void EGOReplanFSM::checkCollisionCallback()
  {

    LocalTrajData *info = &planner_manager_->local_data_;
    auto map = planner_manager_->grid_map_;
    pollNeuralQueryShadow();
    
    if (exec_state_ == WAIT_TARGET || exec_state_ == EMERGENCY_STOP || info->start_time_.seconds() < 1e-5)
      return;

    /* ---------- check lost of depth ---------- */
    if (map->getOdomDepthTimeout())
    {
      RCLCPP_ERROR(node_->get_logger(), "Depth Lost! EMERGENCY_STOP");

      enable_fail_safe_ = false;
      changeFSMExecState(EMERGENCY_STOP, "SAFETY");
      return;
    }

    if (use_neural_primary_ && exec_state_ == EXEC_TRAJ)
    {
      const rclcpp::Time now = rclcpp::Clock().now();
      const bool aligned_snapshot_is_fresh =
          have_neural_primary_snapshot_ &&
          (use_classic_shadow_as_neural_oracle_ || latest_neural_primary_snapshot_traj_id_ == info->traj_id_) &&
          (now - latest_neural_primary_snapshot_stamp_).seconds() <= neural_primary_timeout_;
      const double aligned_snapshot_age =
          have_neural_primary_snapshot_ ? (now - latest_neural_primary_snapshot_stamp_).seconds()
                                        : std::numeric_limits<double>::infinity();
      const bool active_traj_query_pending =
          neural_query_shadow_pending_ && neural_query_shadow_pending_traj_id_ == info->traj_id_;
      const bool recently_dispatched_for_active_traj =
          latest_neural_query_shadow_dispatch_traj_id_ == info->traj_id_ &&
          (now - latest_neural_query_shadow_dispatch_stamp_).seconds() <= neural_query_shadow_refresh_interval_;
      const bool should_refresh_aligned_snapshot =
          !aligned_snapshot_is_fresh ||
          aligned_snapshot_age >= neural_query_shadow_refresh_interval_;

      if (should_refresh_aligned_snapshot &&
          !active_traj_query_pending &&
          !recently_dispatched_for_active_traj)
      {
        dispatchNeuralQueryShadow(*info);
        pollNeuralQueryShadow();
      }
    }

    if (use_neural_safety_guard_ && have_neural_cost_)
    {
      rclcpp::Time now = rclcpp::Clock().now();
      bool cost_is_fresh = (now - latest_neural_cost_stamp_).seconds() <= neural_safety_timeout_;
      bool cooldown_passed = (now - last_neural_guard_trigger_time_).seconds() >= neural_safety_replan_cooldown_;
      if (cost_is_fresh && cooldown_passed && latest_neural_cost_ >= neural_safety_cost_threshold_)
      {
        last_neural_guard_trigger_time_ = now;
        RCLCPP_WARN(node_->get_logger(),
                    "Neural safety guard triggered. neural_cost=%.4f threshold=%.4f",
                    latest_neural_cost_, neural_safety_cost_threshold_);

        if (planFromCurrentTraj())
        {
          changeFSMExecState(EXEC_TRAJ, "NEURAL_SAFETY");
          publishSwarmTrajs(false);
        }
        else
        {
          changeFSMExecState(REPLAN_TRAJ, "NEURAL_SAFETY");
        }
        return;
      }
    }

    if (use_neural_primary_)
    {
      const rclcpp::Time now = rclcpp::Clock().now();
      const bool active_traj_query_pending =
          neural_query_shadow_pending_ && neural_query_shadow_pending_traj_id_ == info->traj_id_;
      const bool seed_query_pending =
          neural_query_shadow_pending_ &&
          neural_query_shadow_pending_traj_id_ < 0 &&
          neural_primary_waiting_for_seed_samples_;
      const bool pending_query_is_within_patience =
          neural_query_shadow_pending_ &&
          (now - neural_query_shadow_request_time_).seconds() <=
              (neural_query_shadow_timeout_ + neural_primary_snapshot_grace_);
      const bool snapshot_is_fresh =
          have_neural_primary_snapshot_ &&
          (use_classic_shadow_as_neural_oracle_ || latest_neural_primary_snapshot_traj_id_ == info->traj_id_) &&
          (now - latest_neural_primary_snapshot_stamp_).seconds() <= neural_primary_timeout_;
      const bool direct_snapshot_bootstrap_is_fresh =
          have_direct_query_snapshot_ &&
          (now - latest_direct_query_snapshot_stamp_).seconds() <= neural_primary_timeout_;
      const bool previous_direct_snapshot_is_within_grace =
          have_direct_query_snapshot_ &&
          (now - latest_direct_query_snapshot_stamp_).seconds() <=
              (neural_primary_timeout_ + neural_primary_snapshot_grace_);
      const bool previous_aligned_snapshot_is_within_grace =
          have_neural_primary_snapshot_ &&
          (now - latest_neural_primary_snapshot_stamp_).seconds() <=
              (neural_primary_timeout_ + neural_primary_snapshot_grace_);
      if (!snapshot_is_fresh)
      {
        if (use_classic_shadow_as_neural_oracle_)
        {
          RCLCPP_WARN_THROTTLE(node_->get_logger(),
                               *node_->get_clock(),
                               1000,
                               "Classic-shadow upper-bound safety skipped one cycle due to missing/stale snapshot.");
          return;
        }
        if ((active_traj_query_pending || seed_query_pending) &&
            (direct_snapshot_bootstrap_is_fresh ||
             previous_direct_snapshot_is_within_grace ||
             previous_aligned_snapshot_is_within_grace ||
             pending_query_is_within_patience))
        {
          RCLCPP_WARN_THROTTLE(node_->get_logger(),
                               *node_->get_clock(),
                               1000,
                               seed_query_pending
                                   ? "Neural-primary safety is waiting for a seed snapshot; a short bootstrap/grace window is active."
                                   : "Neural-primary safety is waiting for a traj-aligned snapshot; current-traj query is still pending and a short bootstrap/grace window is active.");
          return;
        }
        if (direct_snapshot_bootstrap_is_fresh || previous_direct_snapshot_is_within_grace)
        {
          RCLCPP_WARN_THROTTLE(node_->get_logger(),
                               *node_->get_clock(),
                               1000,
                               "Neural-primary safety is waiting for a traj-aligned snapshot; a direct-query bootstrap snapshot is still within the grace window.");
          return;
        }
        RCLCPP_ERROR_THROTTLE(node_->get_logger(),
                              *node_->get_clock(),
                              1000,
                              "Neural-primary safety lost a fresh obstacle snapshot. Switching to EMERGENCY_STOP.");
        enable_fail_safe_ = false;
        changeFSMExecState(EMERGENCY_STOP, "NEURAL_PRIMARY");
        return;
      }

      const bool low_clearance =
          latest_neural_primary_min_clearance_ < neural_hover_clearance_;
      const bool near_support_gate =
          latest_neural_primary_min_clearance_ < neural_support_gate_clearance_;
      double support_uncertainty_discount = 0.0;
      double effective_clearance = latest_neural_primary_min_clearance_;
      if (!use_classic_shadow_as_neural_oracle_ && near_support_gate)
      {
        const double support_deficit =
            std::max(0.0, neural_min_support_ - latest_neural_primary_mean_support_);
        const double low_support_ratio_excess =
            std::max(0.0, latest_neural_primary_low_support_ratio_ - neural_max_low_support_ratio_);
        const double uncertainty_signal = support_deficit + 0.5 * low_support_ratio_excess;
        support_uncertainty_discount =
            neural_support_uncertainty_penalty_ *
            (1.0 - std::exp(-neural_support_uncertainty_gain_ * uncertainty_signal));
        effective_clearance -= support_uncertainty_discount;
      }
      const bool low_support =
          !use_classic_shadow_as_neural_oracle_ &&
          near_support_gate &&
          effective_clearance < neural_hover_clearance_;
      if (low_support || low_clearance)
      {
        if (!low_support && planFromCurrentTraj())
        {
          changeFSMExecState(EXEC_TRAJ, "NEURAL_PRIMARY");
          publishSwarmTrajs(false);
        }
        else
        {
          RCLCPP_WARN(node_->get_logger(),
                      "Neural-primary safety triggered hover. min_clearance=%.3f effective_clearance=%.3f mean_support=%.3f min_support=%.3f low_support_ratio=%.3f discount=%.3f samples=%zu",
                      latest_neural_primary_min_clearance_,
                      effective_clearance,
                      latest_neural_primary_mean_support_,
                      latest_neural_primary_min_support_,
                      latest_neural_primary_low_support_ratio_,
                      support_uncertainty_discount,
                      latest_neural_primary_sample_count_);
          changeFSMExecState(EMERGENCY_STOP, "NEURAL_PRIMARY");
        }
        return;
      }
    }

    /* ---------- check trajectory ---------- */
    constexpr double time_step = 0.01;
    // double t_cur = (ros::Time::now() - info->start_time_).toSec();
    double t_cur = (rclcpp::Clock().now() - info->start_time_).seconds();

    Eigen::Vector3d p_cur = info->position_traj_.evaluateDeBoorT(t_cur);
    const double CLEARANCE = 1.0 * planner_manager_->getSwarmClearance();
    // double t_cur_global = ros::Time::now().toSec();
    double t_cur_global = rclcpp::Clock().now().seconds();

    double t_2_3 = info->duration_ * 2 / 3;
    for (double t = t_cur; t < info->duration_; t += time_step)
    {
      if (t_cur < t_2_3 && t >= t_2_3) // If t_cur < t_2_3, only the first 2/3 partition of the trajectory is considered valid and will get checked.
        break;

      bool occ = false;
      if (!use_neural_primary_)
      {
        occ |= map->getInflateOccupancy(info->position_traj_.evaluateDeBoorT(t));
      }

      for (size_t id = 0; id < planner_manager_->swarm_trajs_buf_.size(); id++)
      {
        if ((planner_manager_->swarm_trajs_buf_.at(id).drone_id != (int)id) || (planner_manager_->swarm_trajs_buf_.at(id).drone_id == planner_manager_->pp_.drone_id))
        {
          continue;
        }

        double t_X = t_cur_global - planner_manager_->swarm_trajs_buf_.at(id).start_time_.seconds();
        Eigen::Vector3d swarm_pridicted = planner_manager_->swarm_trajs_buf_.at(id).position_traj_.evaluateDeBoorT(t_X);
        double dist = (p_cur - swarm_pridicted).norm();

        if (dist < CLEARANCE)
        {
          occ = true;
          break;
        }
      }

      if (occ)
      {

        if (planFromCurrentTraj()) // Make a chance
        {
          changeFSMExecState(EXEC_TRAJ, "SAFETY");
          publishSwarmTrajs(false);
          return;
        }
        else
        {
          if (t - t_cur < emergency_time_) // 0.8s of emergency time
          {
            RCLCPP_WARN(node_->get_logger(), "Suddenly discovered obstacles. emergency stop! time=%f", t - t_cur);

            changeFSMExecState(EMERGENCY_STOP, "SAFETY");
          }
          else
          {
            RCLCPP_WARN(node_->get_logger(), "current traj in collision, replan.");
            changeFSMExecState(REPLAN_TRAJ, "SAFETY");
          }
          return;
        }
        break;
      }
    }
  }

  bool EGOReplanFSM::callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj)
  {

    getLocalTarget();
    const bool request_poly_init = have_new_target_ || flag_use_poly_init;
    bool use_fresh_neural_guidance = false;
    std::string neural_guidance_source = "none";
    rclcpp::Time now = rclcpp::Clock().now();
    bool direct_snapshot_is_fresh = use_neural_primary_ &&
                                    have_direct_query_snapshot_ &&
                                    (now - latest_direct_query_snapshot_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
    bool direct_context_is_fresh = use_neural_primary_ &&
                                   have_direct_query_context_ &&
                                   !latest_direct_query_latent_.empty() &&
                                   (now - latest_direct_query_context_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
    bool direct_guidance_is_fresh = (use_neural_direct_query_guidance_ || use_neural_primary_) &&
                                    have_direct_query_guidance_ &&
                                    !direct_query_guidance_points_.empty() &&
                                    (now - latest_direct_query_guidance_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
    bool topic_guidance_is_fresh = have_neural_field_samples_ &&
                                   (now - latest_neural_field_samples_stamp_).seconds() <= neural_optimizer_guidance_timeout_;

    if (use_neural_primary_)
    {
      if (!direct_snapshot_is_fresh)
      {
        requestNeuralPrimarySeedSamples();
        now = rclcpp::Clock().now();
        direct_snapshot_is_fresh = have_direct_query_snapshot_ &&
                                   (now - latest_direct_query_snapshot_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
        direct_context_is_fresh = have_direct_query_context_ &&
                                  !latest_direct_query_latent_.empty() &&
                                  (now - latest_direct_query_context_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
        direct_guidance_is_fresh = have_direct_query_guidance_ &&
                                   !direct_query_guidance_points_.empty() &&
                                   (now - latest_direct_query_guidance_stamp_).seconds() <= neural_optimizer_guidance_timeout_;
      }

      const bool allow_direct_runtime_only =
          planner_manager_->usingDirectNeuralObstacleTerm() &&
          direct_context_is_fresh;

      if (!direct_snapshot_is_fresh && !allow_direct_runtime_only)
      {
        planner_manager_->clearNeuralObstacleSamples();
        neural_primary_waiting_for_seed_samples_ = true;
        RCLCPP_WARN_THROTTLE(node_->get_logger(),
                             *node_->get_clock(),
                             1000,
                             "Neural-primary rebound replan aborted: no fresh direct-query obstacle samples are available.");
        have_new_target_ = false;
        return false;
      }

      neural_primary_waiting_for_seed_samples_ = false;
      if (direct_context_is_fresh)
      {
        planner_manager_->setDirectNeuralContext(
            latest_direct_query_latent_,
            latest_direct_query_context_position_,
            latest_direct_query_context_orientation_);
      }
      else
      {
        planner_manager_->clearDirectNeuralContext();
      }
      const bool snapshot_support_is_confident =
          use_classic_shadow_as_neural_oracle_ ||
          (latest_direct_query_snapshot_mean_support_ >= neural_min_support_ &&
           latest_direct_query_snapshot_low_support_ratio_ <= neural_max_low_support_ratio_);
      const bool obstacle_free_snapshot_is_far_enough =
          latest_direct_query_snapshot_min_clearance_ >= neural_support_gate_clearance_;
      const bool obstacle_free_snapshot_is_safe =
          !latest_direct_query_snapshot_has_active_samples_ &&
          latest_direct_query_snapshot_sample_count_ > 0 &&
          (snapshot_support_is_confident || obstacle_free_snapshot_is_far_enough) &&
          latest_direct_query_snapshot_min_clearance_ >= neural_hover_clearance_;

      if (direct_guidance_is_fresh)
      {
        RCLCPP_INFO(node_->get_logger(),
                    "Neural-primary planning attempt starts with %zu direct-query samples.",
                    direct_query_guidance_points_.size());
        planner_manager_->setNeuralObstacleSamples(
            direct_query_guidance_points_,
            direct_query_guidance_gradients_,
            direct_query_guidance_clearances_,
            direct_query_guidance_supports_,
            direct_query_guidance_penalties_,
            direct_query_guidance_control_point_indices_,
            neural_direct_query_weight_scale_);
        use_fresh_neural_guidance = true;
        neural_guidance_source = "direct_query";
      }
      else if (obstacle_free_snapshot_is_safe)
      {
        planner_manager_->clearNeuralObstacleSamples();
        use_fresh_neural_guidance = true;
        neural_guidance_source = "direct_query_snapshot";
        RCLCPP_INFO_THROTTLE(node_->get_logger(),
                             *node_->get_clock(),
                             1000,
                             "Neural-primary planning uses a fresh obstacle-free snapshot. min_clearance=%.3f mean_support=%.3f low_support_ratio=%.3f",
                             latest_direct_query_snapshot_min_clearance_,
                             latest_direct_query_snapshot_mean_support_,
                             latest_direct_query_snapshot_low_support_ratio_);
      }
      else
      {
        if (allow_direct_runtime_only)
        {
          planner_manager_->clearNeuralObstacleSamples();
          use_fresh_neural_guidance = true;
          neural_guidance_source = direct_snapshot_is_fresh ? "direct_runtime_only_snapshot" : "direct_runtime_only";
          RCLCPP_WARN_THROTTLE(node_->get_logger(),
                               *node_->get_clock(),
                               1000,
                               "Neural-primary planning proceeds with direct neural runtime only. snapshot_fresh=%d active_samples=%zu min_clearance=%.3f mean_support=%.3f low_support_ratio=%.3f",
                               direct_snapshot_is_fresh ? 1 : 0,
                               latest_direct_query_snapshot_active_sample_count_,
                               latest_direct_query_snapshot_min_clearance_,
                               latest_direct_query_snapshot_mean_support_,
                               latest_direct_query_snapshot_low_support_ratio_);
        }
        else
        {
          planner_manager_->clearNeuralObstacleSamples();
          planner_manager_->clearDirectNeuralContext();
          neural_primary_waiting_for_seed_samples_ = true;
          RCLCPP_WARN_THROTTLE(node_->get_logger(),
                               *node_->get_clock(),
                               1000,
                               "Neural-primary rebound replan aborted: snapshot is fresh but lacks usable obstacle constraints. active_samples=%zu min_clearance=%.3f mean_support=%.3f low_support_ratio=%.3f",
                               latest_direct_query_snapshot_active_sample_count_,
                               latest_direct_query_snapshot_min_clearance_,
                               latest_direct_query_snapshot_mean_support_,
                               latest_direct_query_snapshot_low_support_ratio_);
          have_new_target_ = false;
          return false;
        }
      }
    }

    if (use_neural_optimizer_guidance_)
    {
      if (!use_neural_primary_ && direct_guidance_is_fresh)
      {
        planner_manager_->setNeuralObstacleSamples(
            direct_query_guidance_points_,
            direct_query_guidance_gradients_,
            direct_query_guidance_clearances_,
            direct_query_guidance_supports_,
            direct_query_guidance_penalties_,
            direct_query_guidance_control_point_indices_,
            neural_direct_query_weight_scale_);
        use_fresh_neural_guidance = true;
        neural_guidance_source = "direct_query";
        RCLCPP_INFO_THROTTLE(node_->get_logger(),
                             *node_->get_clock(),
                             2000,
                             "Applying fresh direct-query neural guidance during rebound replan. source_traj_id=%d samples=%zu",
                             latest_direct_query_guidance_traj_id_,
                             direct_query_guidance_points_.size());
      }
      else if (!use_neural_primary_ && topic_guidance_is_fresh)
      {
        use_fresh_neural_guidance = true;
        neural_guidance_source = "monitor_samples";
        RCLCPP_INFO_THROTTLE(node_->get_logger(),
                             *node_->get_clock(),
                             2000,
                             "Applying fresh monitor neural guidance during rebound replan.");
      }
      else if (!use_neural_primary_)
      {
        planner_manager_->clearNeuralObstacleSamples();
        have_neural_field_samples_ = false;
        have_direct_query_guidance_ = false;
      }
    }

    bool plan_and_refine_success =
        planner_manager_->reboundReplan(start_pt_, start_vel_, start_acc_, local_target_pt_, local_target_vel_, request_poly_init, flag_randomPolyTraj);
    if (!plan_and_refine_success && use_fresh_neural_guidance)
    {
      planner_manager_->clearNeuralObstacleSamples();
      planner_manager_->clearDirectNeuralContext();
      if (neural_guidance_source == "direct_query")
      {
        have_direct_query_guidance_ = false;
      }
      else
      {
        have_neural_field_samples_ = false;
      }
      RCLCPP_WARN(node_->get_logger(),
                  "Neural obstacle attempt failed; source=%s no classical retry will be used.",
                  neural_guidance_source.c_str());
    }
    else if (use_neural_primary_)
    {
      planner_manager_->clearDirectNeuralContext();
    }
    if (plan_and_refine_success)
    {
      neural_primary_waiting_for_seed_samples_ = false;
    }
    have_new_target_ = false;

    cout << "refine_success=" << plan_and_refine_success << endl;

    if (plan_and_refine_success)
    {

      auto info = &planner_manager_->local_data_;

      traj_utils::msg::Bspline bspline;
      bspline.order = 3;
      bspline.start_time = info->start_time_;
      bspline.traj_id = info->traj_id_;

      Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
      bspline.pos_pts.reserve(pos_pts.cols());
      for (int i = 0; i < pos_pts.cols(); ++i)
      {
        geometry_msgs::msg::Point pt;
        pt.x = pos_pts(0, i);
        pt.y = pos_pts(1, i);
        pt.z = pos_pts(2, i);
        bspline.pos_pts.push_back(pt);
      }

      Eigen::VectorXd knots = info->position_traj_.getKnot();

      bspline.knots.reserve(knots.rows());
      for (int i = 0; i < knots.rows(); ++i)
      {
        bspline.knots.push_back(knots(i));
      }

      /* 1. publish traj to traj_server */
      bspline_pub_->publish(bspline);

      /* 2. publish traj to the next drone of swarm */

      /* 3. publish traj for visualization */
      visualization_->displayOptimalList(info->position_traj_.get_control_points(), 0);
      if (publish_classic_field_samples_)
      {
        publishClassicFieldSamples();
      }
      dispatchNeuralQueryShadow(*info);
    }

    return plan_and_refine_success;
  }

  void EGOReplanFSM::publishSwarmTrajs(bool startup_pub)
  {
    auto info = &planner_manager_->local_data_;

    traj_utils::msg::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.drone_id = planner_manager_->pp_.drone_id;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i)
    {
      geometry_msgs::msg::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();

    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i)
    {
      bspline.knots.push_back(knots(i));
    }

    if (startup_pub)
    {
      multi_bspline_msgs_buf_.drone_id_from = planner_manager_->pp_.drone_id; // zx-todo
      if ((int)multi_bspline_msgs_buf_.traj.size() == planner_manager_->pp_.drone_id + 1)
      {
        multi_bspline_msgs_buf_.traj.back() = bspline;
      }
      else if ((int)multi_bspline_msgs_buf_.traj.size() == planner_manager_->pp_.drone_id)
      {
        multi_bspline_msgs_buf_.traj.push_back(bspline);
      }
      else
      {
        RCLCPP_ERROR(node_->get_logger(), "Wrong traj nums and drone_id pair!!! traj.size()=%d, drone_id=%d", (int)multi_bspline_msgs_buf_.traj.size(), planner_manager_->pp_.drone_id);
        // return plan_and_refine_success;
      }
      // swarm_trajs_pub_.publish(multi_bspline_msgs_buf_);
      swarm_trajs_pub_->publish(multi_bspline_msgs_buf_);
    }

    broadcast_bspline_pub_->publish(bspline);
  }

  bool EGOReplanFSM::callEmergencyStop(Eigen::Vector3d stop_pos)
  {

    planner_manager_->EmergencyStop(stop_pos);

    auto info = &planner_manager_->local_data_;

    /* publish traj */
    traj_utils::msg::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i)
    {
      geometry_msgs::msg::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();
    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i)
    {
      bspline.knots.push_back(knots(i));
    }

    bspline_pub_->publish(bspline);

    return true;
  }

  void EGOReplanFSM::getLocalTarget()
  {
    double t;

    double t_step = planning_horizen_ / 20 / planner_manager_->pp_.max_vel_;
    double dist_min = 9999, dist_min_t = 0.0;
    for (t = planner_manager_->global_data_.last_progress_time_; t < planner_manager_->global_data_.global_duration_; t += t_step)
    {
      Eigen::Vector3d pos_t = planner_manager_->global_data_.getPosition(t);
      double dist = (pos_t - start_pt_).norm();

      if (t < planner_manager_->global_data_.last_progress_time_ + 1e-5 && dist > planning_horizen_)
      {
        // Important cornor case!
        for (; t < planner_manager_->global_data_.global_duration_; t += t_step)
        {
          Eigen::Vector3d pos_t_temp = planner_manager_->global_data_.getPosition(t);
          double dist_temp = (pos_t_temp - start_pt_).norm();
          if (dist_temp < planning_horizen_)
          {
            pos_t = pos_t_temp;
            dist = (pos_t - start_pt_).norm();
            cout << "Escape cornor case \"getLocalTarget\"" << endl;
            break;
          }
        }
      }

      if (dist < dist_min)
      {
        dist_min = dist;
        dist_min_t = t;
      }

      if (dist >= planning_horizen_)
      {
        local_target_pt_ = pos_t;
        planner_manager_->global_data_.last_progress_time_ = dist_min_t;
        break;
      }
    }
    if (t > planner_manager_->global_data_.global_duration_) // Last global point
    {
      local_target_pt_ = end_pt_;
      planner_manager_->global_data_.last_progress_time_ = planner_manager_->global_data_.global_duration_;
    }

    if ((end_pt_ - local_target_pt_).norm() < (planner_manager_->pp_.max_vel_ * planner_manager_->pp_.max_vel_) / (2 * planner_manager_->pp_.max_acc_))
    {
      local_target_vel_ = Eigen::Vector3d::Zero();
    }
    else
    {
      local_target_vel_ = planner_manager_->global_data_.getVelocity(t);
    }
  }

} // namespace ego_planner

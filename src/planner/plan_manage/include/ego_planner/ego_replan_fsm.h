#ifndef _REBO_REPLAN_FSM_H_
#define _REBO_REPLAN_FSM_H_

#include <Eigen/Eigen>
#include <algorithm>
#include <iostream>
#include <limits>
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "learning_frontend/srv/batch_distance_field_query.hpp"
#include <vector>
#include <optional>
#include "visualization_msgs/msg/marker.hpp"

#include "bspline_opt/bspline_optimizer.h"
#include "plan_env/grid_map.h"
#include "traj_utils/msg/bspline.hpp"
#include "traj_utils/msg/multi_bsplines.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "traj_utils/msg/data_disp.hpp"
#include "ego_planner/planner_manager.h"
#include "traj_utils/planning_visualization.h"

using std::vector;

namespace ego_planner
{

  class EGOReplanFSM
  {

  private:
    /* ---------- flag ---------- */
    enum FSM_EXEC_STATE
    {
      INIT,
      WAIT_TARGET,
      GEN_NEW_TRAJ,
      REPLAN_TRAJ,
      EXEC_TRAJ,
      EMERGENCY_STOP,
      SEQUENTIAL_START
    };
    enum TARGET_TYPE
    {
      MANUAL_TARGET = 1,
      PRESET_TARGET = 2,
      REFENCE_PATH = 3
    };

    /* planning utils */
    EGOPlannerManager::Ptr planner_manager_;
    PlanningVisualization::Ptr visualization_;
    traj_utils::msg::DataDisp data_disp_;
    traj_utils::msg::MultiBsplines multi_bspline_msgs_buf_;

    /* parameters */
    int target_type_; // 1 mannual select, 2 hard code
    double no_replan_thresh_, replan_thresh_;
    double waypoints_[50][3];
    int waypoint_num_, wp_id_;
    double planning_horizen_, planning_horizen_time_;
    double emergency_time_;
    bool flag_realworld_experiment_;
    bool enable_fail_safe_;

    /* planning data */
    bool have_trigger_, have_target_, have_odom_, have_new_target_, have_recv_pre_agent_;
    FSM_EXEC_STATE exec_state_;
    int continously_called_times_{0};
    bool use_neural_safety_guard_{false};
    bool use_neural_optimizer_guidance_{false};
    bool use_neural_primary_{false};
    bool publish_classic_field_samples_{true};
    bool use_neural_query_shadow_{false};
    bool use_neural_direct_query_guidance_{false};
    bool use_classic_shadow_as_neural_oracle_{false};
    bool have_neural_cost_{false};
    bool have_neural_field_samples_{false};
    bool have_direct_query_guidance_{false};
    bool have_direct_query_snapshot_{false};
    bool have_direct_query_context_{false};
    bool latest_direct_query_snapshot_has_active_samples_{false};
    bool have_neural_primary_snapshot_{false};
    bool neural_primary_waiting_for_seed_samples_{false};
    double latest_neural_cost_{0.0};
    double neural_safety_cost_threshold_{0.1};
    double neural_safety_timeout_{0.5};
    double neural_safety_replan_cooldown_{0.5};
    double neural_optimizer_guidance_timeout_{0.5};
    double neural_primary_timeout_{0.5};
    double neural_query_shadow_timeout_{0.2};
    double neural_query_shadow_refresh_interval_{0.12};
    double neural_primary_snapshot_grace_{0.25};
    double neural_direct_query_safe_margin_{0.28};
    double neural_direct_query_weight_scale_{0.35};
    double neural_direct_query_min_penalty_{1.0e-2};
    double neural_direct_query_sample_dt_{0.05};
    int neural_direct_query_max_samples_{8};
    int neural_direct_query_max_query_points_{48};
    double neural_min_support_{0.5};
    double neural_max_low_support_ratio_{0.35};
    double neural_hover_clearance_{0.2};
    double neural_support_gate_clearance_{0.45};
    double neural_support_uncertainty_penalty_{0.10};
    double neural_support_uncertainty_gain_{6.0};
    int neural_max_consecutive_plan_failures_{20};
    rclcpp::Time latest_neural_cost_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time last_neural_guard_trigger_time_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_neural_field_samples_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_direct_query_guidance_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_direct_query_snapshot_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_direct_query_context_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_neural_primary_snapshot_stamp_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time neural_query_shadow_request_time_{0, 0, RCL_SYSTEM_TIME};
    rclcpp::Time latest_neural_query_shadow_dispatch_stamp_{0, 0, RCL_SYSTEM_TIME};
    bool neural_query_shadow_pending_{false};
    size_t neural_query_shadow_pending_points_{0};
    int neural_query_shadow_pending_traj_id_{-1};
    int latest_neural_query_shadow_dispatch_traj_id_{-1};
    int latest_direct_query_guidance_traj_id_{-1};
    int latest_direct_query_context_traj_id_{-1};
    int latest_neural_primary_snapshot_traj_id_{-1};
    size_t neural_query_shadow_request_count_{0};
    size_t neural_query_shadow_success_count_{0};
    size_t neural_query_shadow_timeout_count_{0};
    size_t neural_query_shadow_failure_count_{0};
    rclcpp::Client<learning_frontend::srv::BatchDistanceFieldQuery>::SharedPtr neural_query_shadow_client_;
    std::optional<rclcpp::Client<learning_frontend::srv::BatchDistanceFieldQuery>::FutureAndRequestId> neural_query_shadow_future_;
    std::vector<Eigen::Vector3d> direct_query_guidance_points_;
    std::vector<Eigen::Vector3d> direct_query_guidance_gradients_;
    std::vector<double> direct_query_guidance_clearances_;
    std::vector<double> direct_query_guidance_supports_;
    std::vector<double> direct_query_guidance_penalties_;
    std::vector<int> direct_query_guidance_control_point_indices_;
    std::vector<float> latest_direct_query_latent_;
    Eigen::Vector3d latest_direct_query_context_position_{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond latest_direct_query_context_orientation_{Eigen::Quaterniond::Identity()};
    int latest_direct_query_snapshot_traj_id_{-1};
    double latest_direct_query_snapshot_min_clearance_{std::numeric_limits<double>::infinity()};
    double latest_direct_query_snapshot_min_support_{1.0};
    double latest_direct_query_snapshot_mean_support_{1.0};
    double latest_direct_query_snapshot_low_support_ratio_{0.0};
    size_t latest_direct_query_snapshot_sample_count_{0};
    size_t latest_direct_query_snapshot_active_sample_count_{0};
    std::vector<Eigen::Vector3d> latest_monitor_guidance_points_;
    std::vector<Eigen::Vector3d> latest_monitor_guidance_gradients_;
    std::vector<double> latest_monitor_guidance_clearances_;
    std::vector<double> latest_monitor_guidance_supports_;
    std::vector<double> latest_monitor_guidance_penalties_;
    std::vector<int> latest_monitor_guidance_control_point_indices_;
    double latest_neural_primary_min_clearance_{std::numeric_limits<double>::infinity()};
    double latest_neural_primary_min_support_{1.0};
    double latest_neural_primary_mean_support_{1.0};
    double latest_neural_primary_low_support_ratio_{0.0};
    size_t latest_neural_primary_sample_count_{0};
    size_t guidance_direction_compare_events_{0};
    size_t guidance_direction_compare_total_matches_{0};
    size_t guidance_direction_compare_aligned_count_{0};
    size_t guidance_direction_compare_opposite_count_{0};
    double guidance_direction_compare_sum_cosine_{0.0};
    double guidance_direction_compare_sum_abs_cosine_{0.0};
    double neural_direct_query_envelope_radius_{0.35};
    std::vector<Eigen::Vector3d> neural_query_shadow_pending_query_points_;
    std::vector<int> neural_query_shadow_pending_control_point_indices_;

    Eigen::Vector3d odom_pos_, odom_vel_, odom_acc_; // odometry state
    Eigen::Quaterniond odom_orient_;

    Eigen::Vector3d init_pt_, start_pt_, start_vel_, start_acc_, start_yaw_; // start state
    Eigen::Vector3d end_pt_, end_vel_;                                       // goal state
    Eigen::Vector3d local_target_pt_, local_target_vel_;                     // local target state
    std::vector<Eigen::Vector3d> wps_;
    int current_wp_;

    bool flag_escape_emergency_;

    /* ROS utils */
    rclcpp::Node::SharedPtr node_;
    rclcpp::TimerBase::SharedPtr exec_timer_, safety_timer_;

    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr waypoint_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<traj_utils::msg::MultiBsplines>::SharedPtr swarm_trajs_sub_;
    rclcpp::Subscription<traj_utils::msg::Bspline>::SharedPtr broadcast_bspline_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr trigger_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr neural_cost_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr neural_field_samples_sub_;

    // rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr replan_pub_;
    // rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr new_pub_;
    rclcpp::Publisher<traj_utils::msg::Bspline>::SharedPtr bspline_pub_;
    rclcpp::Publisher<traj_utils::msg::DataDisp>::SharedPtr data_disp_pub_;
    rclcpp::Publisher<traj_utils::msg::MultiBsplines>::SharedPtr swarm_trajs_pub_;
    rclcpp::Publisher<traj_utils::msg::Bspline>::SharedPtr broadcast_bspline_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr classic_field_samples_pub_;

    /* helper functions */
    bool callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj); // front-end and back-end method
    bool callEmergencyStop(Eigen::Vector3d stop_pos);                          // front-end and back-end method
    bool planFromGlobalTraj(const int trial_times = 1);
    bool planFromCurrentTraj(const int trial_times = 1);

    /* return value: std::pair< Times of the same state be continuously called, current continuously called state > */
    void changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call);
    std::pair<int, EGOReplanFSM::FSM_EXEC_STATE> timesOfConsecutiveStateCalls();
    void printFSMExecState();

    void readGivenWps();
    void planNextWaypoint(const Eigen::Vector3d next_wp);
    void getLocalTarget();

    /* ROS functions */
    void execFSMCallback();
    void checkCollisionCallback();
    void waypointCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg);
    void triggerCallback(const std::shared_ptr<const geometry_msgs::msg::PoseStamped> &msg);
    void odometryCallback(const std::shared_ptr<const nav_msgs::msg::Odometry> &msg);
    void swarmTrajsCallback(const std::shared_ptr<const traj_utils::msg::MultiBsplines> &msg);
    void BroadcastBsplineCallback(const std::shared_ptr<const traj_utils::msg::Bspline> &msg);
    void neuralCostCallback(const std::shared_ptr<const std_msgs::msg::Float32> &msg);
    void neuralFieldSamplesCallback(const std::shared_ptr<const std_msgs::msg::Float32MultiArray> &msg);
    void clearDirectQueryGuidanceCache();
    bool cacheDirectQueryGuidanceSamples(
        const learning_frontend::srv::BatchDistanceFieldQuery::Response &response,
        const std::vector<Eigen::Vector3d> &query_points,
        const std::vector<int> &control_point_indices,
        int traj_id,
        const std::string &source_tag);
    bool requestNeuralPrimarySeedSamples();
    bool evaluateClassicShadowAsNeuralOracle(const std::vector<Eigen::Vector3d> &query_points,
                                             const std::vector<int> &control_point_indices,
                                             int traj_id,
                                             const std::string &source_tag);
    void ingestDistanceFieldQueryResponse(const learning_frontend::srv::BatchDistanceFieldQuery::Response &response,
                                          int traj_id,
                                          double roundtrip_ms);
    void pollNeuralQueryShadow();
    void dispatchNeuralQueryShadow(LocalTrajData &traj_data);
    void publishClassicFieldSamples();
    void publishClassicFieldSamplesForQueryPoints(const std::vector<Eigen::Vector3d> &query_points,
                                                  const std::vector<int> &control_point_indices);
    void compareMonitorAndClassicGuidance(const std::vector<Eigen::Vector3d> &classic_query_points,
                                          const std::vector<Eigen::Vector3d> &classic_clearance_gradients,
                                          const std::vector<int> &classic_control_point_indices);

    bool checkCollision();
    void publishSwarmTrajs(bool startup_pub);

  public:
    EGOReplanFSM(/* args */)
    {
    }
    ~EGOReplanFSM()
    {
    }

    void init(rclcpp::Node::SharedPtr &node);

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

} // namespace ego_planner

#endif

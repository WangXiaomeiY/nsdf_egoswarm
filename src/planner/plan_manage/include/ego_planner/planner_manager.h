#ifndef _PLANNER_MANAGER_H_
#define _PLANNER_MANAGER_H_

#include <stdlib.h>

#include <bspline_opt/bspline_optimizer.h>
#include <bspline_opt/uniform_bspline.h>
#include <traj_utils/msg/data_disp.hpp>
#include <plan_env/grid_map.h>
#include <plan_env/obj_predictor.h>
#include <traj_utils/plan_container.hpp>
#include <rclcpp/rclcpp.hpp>
#include <traj_utils/planning_visualization.h>

namespace ego_planner
{

  // Fast Planner Manager
  // Key algorithms of mapping and planning are called

  class EGOPlannerManager
  {
    // SECTION stable
  public:
    EGOPlannerManager();
    ~EGOPlannerManager();

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /* main planning interface */
    bool reboundReplan(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel, Eigen::Vector3d start_acc,
                       Eigen::Vector3d end_pt, Eigen::Vector3d end_vel, bool flag_polyInit, bool flag_randomPolyTraj);
    bool EmergencyStop(Eigen::Vector3d stop_pos);
    bool planGlobalTraj(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                        const Eigen::Vector3d &end_pos, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc);
    bool planGlobalTrajWaypoints(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                                 const std::vector<Eigen::Vector3d> &waypoints, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc);

    void initPlanModules(rclcpp::Node::SharedPtr &node, PlanningVisualization::Ptr vis = NULL);

    void deliverTrajToOptimizer(void) { bspline_optimizer_->setSwarmTrajs(&swarm_trajs_buf_); };

    void setDroneIdtoOpt(void) { bspline_optimizer_->setDroneId(pp_.drone_id); }
    void setNeuralObstacleSamples(const std::vector<Eigen::Vector3d> &query_points,
                                  const std::vector<Eigen::Vector3d> &clearance_gradients,
                                  const std::vector<double> &clearances,
                                  const std::vector<double> &supports,
                                  const std::vector<double> &penalties,
                                  const std::vector<int> &control_point_indices,
                                  double weight_scale = 1.0);
    void setDirectNeuralContext(const std::vector<float> &latent,
                                const Eigen::Vector3d &world_position,
                                const Eigen::Quaterniond &world_orientation);
    void clearDirectNeuralContext();
    void clearNeuralObstacleSamples();
    void getClassicalFieldSamples(std::vector<Eigen::Vector3d> &query_points,
                                  std::vector<Eigen::Vector3d> &clearance_gradients,
                                  std::vector<double> &clearances,
                                  std::vector<double> &penalties,
                                  std::vector<int> &control_point_indices) const;
    void evaluateClassicalFieldAtQueryPoints(const std::vector<Eigen::Vector3d> &query_points,
                                             std::vector<Eigen::Vector3d> &clearance_gradients,
                                             std::vector<double> &clearances,
                                             std::vector<double> &supports) const;

    double getSwarmClearance(void) { return bspline_optimizer_->getSwarmClearance(); }
    double getObstacleClearance(void) const
    {
      return bspline_optimizer_ ? bspline_optimizer_->getObstacleClearance() : 0.2;
    }
    bool usingDirectNeuralObstacleTerm(void) const;

    bool checkCollision(int drone_id);
    

    PlanParameters pp_;
    LocalTrajData local_data_;
    GlobalTrajData global_data_;
    GridMap::Ptr grid_map_;
    fast_planner::ObjPredictor::Ptr obj_predictor_;    
    SwarmTrajData swarm_trajs_buf_;

  private:
    /* main planning algorithms & modules */
    PlanningVisualization::Ptr visualization_;

    struct NeuralSeedSample
    {
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW
      Eigen::Vector3d query_point;
      Eigen::Vector3d boundary_point;
      Eigen::Vector3d direction;
      double clearance{0.0};
      double support{0.0};
    };

    // ros::Publisher obj_pub_; //zx-todo 

    BsplineOptimizer::Ptr bspline_optimizer_;

    int continous_failures_count_{0};
    bool use_neural_seed_shaper_{true};
    double neural_seed_min_support_{0.5};
    int neural_seed_shaping_iterations_{2};
    double neural_seed_extra_margin_{0.08};
    double neural_seed_influence_radius_{0.8};
    double neural_seed_max_shift_{0.35};
    double neural_seed_neighbor_spread_{0.35};
    double neural_seed_detour_offset_{0.3};
    std::vector<NeuralSeedSample, Eigen::aligned_allocator<NeuralSeedSample>> neural_seed_samples_;

    void updateTrajInfo(const UniformBspline &position_traj, const rclcpp::Time time_now);
    bool evaluateClassicalFieldAtQueryPoint(const Eigen::Vector3d &query_point,
                                            Eigen::Vector3d &clearance_gradient,
                                            double &signed_clearance,
                                            double &support) const;

    void reparamBspline(UniformBspline &bspline, vector<Eigen::Vector3d> &start_end_derivative, double ratio, Eigen::MatrixXd &ctrl_pts, double &dt,
                        double &time_inc);

    bool refineTrajAlgo(UniformBspline &traj, vector<Eigen::Vector3d> &start_end_derivative, double ratio, double &ts, Eigen::MatrixXd &optimal_control_points);
    bool shapePointSetWithNeuralSamples(std::vector<Eigen::Vector3d> &point_set,
                                        const Eigen::Vector3d &start_pt,
                                        const Eigen::Vector3d &target_pt,
                                        const Eigen::Vector3d &detour_axis = Eigen::Vector3d::Zero(),
                                        double detour_scale = 0.0) const;
    bool injectNeuralLaunchPrefix(std::vector<Eigen::Vector3d> &point_set,
                                  const Eigen::Vector3d &start_pt,
                                  const Eigen::Vector3d &target_pt,
                                  const Eigen::Vector3d &detour_axis,
                                  double detour_scale) const;
    void buildNeuralSeedCandidates(const std::vector<Eigen::Vector3d> &base_point_set,
                                   const Eigen::Vector3d &start_pt,
                                   const Eigen::Vector3d &target_pt,
                                   std::vector<std::vector<Eigen::Vector3d>> &seed_candidates) const;

    // !SECTION stable

    // SECTION developing

  public:
    typedef unique_ptr<EGOPlannerManager> Ptr;

    // !SECTION
  };
} // namespace ego_planner

#endif

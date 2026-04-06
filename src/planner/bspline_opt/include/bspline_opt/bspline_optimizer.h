#ifndef _BSPLINE_OPTIMIZER_H_
#define _BSPLINE_OPTIMIZER_H_

#include <Eigen/Eigen>
#include <path_searching/dyn_a_star.h>
#include <bspline_opt/uniform_bspline.h>
#include <bspline_opt/neural_field_runtime.h>
#include <plan_env/grid_map.h>
#include <plan_env/obj_predictor.h>
#include <rclcpp/rclcpp.hpp>
#include "bspline_opt/lbfgs.hpp"
#include <traj_utils/plan_container.hpp>
#include <limits>
#include <memory>

// Gradient and elasitc band optimization

// Input: a signed distance field and a sequence of points
// Output: the optimized sequence of points
// The format of points: N x 3 matrix, each row is a point
namespace ego_planner
{

  class ControlPoints
  {
  public:
    double clearance;
    int size;
    Eigen::MatrixXd points;
    std::vector<std::vector<Eigen::Vector3d>> base_point; // The point at the statrt of the direction vector (collision point)
    std::vector<std::vector<Eigen::Vector3d>> direction;  // Direction vector, must be normalized.
    std::vector<bool> flag_temp;                          // A flag that used in many places. Initialize it everytime before using it.
    // std::vector<bool> occupancy;

    void resize(const int size_set)
    {
      size = size_set;

      base_point.clear();
      direction.clear();
      flag_temp.clear();
      // occupancy.clear();

      points.resize(3, size_set);
      base_point.resize(size);
      direction.resize(size);
      flag_temp.resize(size);
      // occupancy.resize(size);
    }

    void segment(ControlPoints &buf, const int start, const int end)
    {

      if (start < 0 || end >= size || points.rows() != 3)
      {
        RCLCPP_ERROR(rclcpp::get_logger("segment"), "Wrong segment index! start=%d, end=%d", start, end);
        return;
      }

      buf.resize(end - start + 1);
      buf.points = points.block(0, start, 3, end - start + 1);
      buf.clearance = clearance;
      buf.size = end - start + 1;
      for (int i = start; i <= end; i++)
      {
        buf.base_point[i - start] = base_point[i];
        buf.direction[i - start] = direction[i];

        // if ( buf.base_point[i - start].size() > 1 )
        // {
        //   ROS_ERROR("buf.base_point[i - start].size()=%d, base_point[i].size()=%d", buf.base_point[i - start].size(), base_point[i].size());
        // }
      }

      // cout << "RichInfoOneSeg_temp, insede" << endl;
      // for ( int k=0; k<buf.size; k++ )
      //   if ( buf.base_point[k].size() > 0 )
      //   {
      //     cout << "###" << buf.points.col(k).transpose() << endl;
      //     for (int k2 = 0; k2 < buf.base_point[k].size(); k2++)
      //     {
      //       cout << "      " << buf.base_point[k][k2].transpose() << " @ " << buf.direction[k][k2].transpose() << endl;
      //     }
      //   }
    }
  };

  class BsplineOptimizer
  {

  public:
    BsplineOptimizer() {}
    ~BsplineOptimizer() {}

    /* main API */
    void setEnvironment(const GridMap::Ptr &map);
    void setEnvironment(const GridMap::Ptr &map, const fast_planner::ObjPredictor::Ptr mov_obj);
    void setParam(rclcpp::Node::SharedPtr node);
    Eigen::MatrixXd BsplineOptimizeTraj(const Eigen::MatrixXd &points, const double &ts,
                                        const int &cost_function, int max_num_id, int max_time_id);

    /* helper function */

    // required inputs
    void setControlPoints(const Eigen::MatrixXd &points);
    void setBsplineInterval(const double &ts);
    void setSwarmTrajs(SwarmTrajData *swarm_trajs_ptr);
    void setDroneId(const int drone_id);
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
    void setDirectNeuralLatent(const std::vector<float> &latent);
    void clearDirectNeuralContext();
    void clearNeuralObstacleSamples();

    // optional inputs
    void setGuidePath(const vector<Eigen::Vector3d> &guide_pt);
    void setWaypoints(const vector<Eigen::Vector3d> &waypts,
                      const vector<int> &waypt_idx); // N-2 constraints at most
    void setLocalTargetPt(const Eigen::Vector3d local_target_pt) { local_target_pt_ = local_target_pt; };

    void optimize();

    ControlPoints getControlPoints() { return cps_; };

    AStar::Ptr a_star_;
    std::vector<Eigen::Vector3d> ref_pts_;

    std::vector<ControlPoints> distinctiveTrajs(vector<std::pair<int, int>> segments);
    std::vector<std::pair<int, int>> initControlPoints(Eigen::MatrixXd &init_points, bool flag_first_init = true);
    bool BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double ts); // must be called after initControlPoints()
    bool BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points, double &final_cost, const ControlPoints &control_points, double ts);
    bool BsplineOptimizeTrajRefine(const Eigen::MatrixXd &init_points, const double ts, Eigen::MatrixXd &optimal_points);

    inline int getOrder(void) { return order_; }
    inline double getSwarmClearance(void) { return swarm_clearance_; }
    inline bool usingNeuralObstacleOracle(void) const { return use_neural_obstacle_oracle_; }
    inline bool usingDirectNeuralObstacleTerm(void) const { return use_direct_neural_obstacle_term_; }
    inline double getObstacleClearance(void) const
    {
      return use_neural_obstacle_oracle_ ? neural_obstacle_clearance_ : dist0_;
    }

  private:
    GridMap::Ptr grid_map_;
    fast_planner::ObjPredictor::Ptr moving_objs_;
    SwarmTrajData *swarm_trajs_{NULL}; // Can not use shared_ptr and no need to free
    int drone_id_;

    enum FORCE_STOP_OPTIMIZE_TYPE
    {
      DONT_STOP,
      STOP_FOR_REBOUND,
      STOP_FOR_ERROR
    } force_stop_type_;

    // main input
    // Eigen::MatrixXd control_points_;     // B-spline control points, N x dim
    double bspline_interval_; // B-spline knot span
    Eigen::Vector3d end_pt_;  // end of the trajectory
    // int             dim_;                // dimension of the B-spline
    //
    vector<Eigen::Vector3d> guide_pts_; // geometric guiding path points, N-6
    vector<Eigen::Vector3d> waypoints_; // waypts constraints
    vector<int> waypt_idx_;             // waypts constraints index
                                        //
    int max_num_id_, max_time_id_;      // stopping criteria
    int cost_function_;                 // used to determine objective function
    double start_time_;                 // global time for moving obstacles

    /* optimization parameters */
    int order_;                    // bspline degree
    double lambda1_;               // jerk smoothness weight
    double lambda2_, new_lambda2_; // distance weight
    double lambda3_;               // feasibility weight
    double lambda4_;               // curve fitting
    bool use_neural_guidance_{false};
    bool use_neural_obstacle_oracle_{false};
    bool use_direct_neural_obstacle_term_{false};
    bool use_indexed_neural_guidance_{false};
    double lambda_neural_guidance_{0.03};
    double indexed_neural_guidance_weight_scale_{0.35};
    double indexed_guidance_max_alignment_distance_{0.3};
    double indexed_guidance_min_penalty_{0.03};
    double indexed_guidance_max_distance_gap_{0.2};
    double neural_guidance_max_sample_distance_{0.6};
    double neural_guidance_min_penalty_{1.0e-2};
    double neural_guidance_penalty_cap_{0.03};
    double neural_guidance_softness_{0.15};
    double neural_guidance_query_distance_scale_{0.35};
    double neural_guidance_max_dist_err_{0.35};
    double neural_obstacle_min_support_{0.5};
    double neural_obstacle_clearance_{0.2};
    double direct_neural_query_dt_{0.08};
    int direct_neural_max_samples_{48};
    double direct_neural_time_sample_scale_{1.0};
    double direct_neural_weight_scale_{0.4};
    double direct_neural_reliability_penalty_{0.7};
    double direct_neural_support_target_{0.6};
    double direct_neural_support_gain_{8.0};
    double direct_neural_distance_gate_{0.8};
    double direct_neural_distance_gate_scale_{0.12};
    double direct_neural_error_soft_cap_{0.3};
    double direct_neural_gradient_cap_{0.6};
    double direct_neural_trajectory_smoothing_{0.5};
    double direct_neural_trajectory_weight_soft_cap_{0.0};
    double direct_neural_tail_weight_scale_{1.0};
    double direct_neural_gradient_consistency_target_{0.0};
    double direct_neural_gradient_consistency_min_scale_{1.0};
    double direct_neural_lbfgs_step_bound_{0.0};
    int direct_neural_lbfgs_mem_size_{16};
    double direct_neural_lbfgs_g_epsilon_{0.01};
    double direct_neural_lbfgs_f_dec_coeff_{1.0e-4};
    double direct_neural_lbfgs_curvature_coeff_{0.7};
    int direct_neural_lbfgs_max_linesearch_{80};
    double direct_neural_solver_retry_scale_{0.5};
    int direct_neural_solver_retry_attempts_{0};
    double direct_neural_warmup_initial_scale_{0.7};
    int direct_neural_warmup_iterations_{4};
    int direct_neural_restart_warmup_rounds_{1};
    std::string direct_neural_runtime_backend_{"none"};
    std::string direct_neural_checkpoint_path_;
    int neural_oracle_max_restart_nums_{6};
    int neural_oracle_precondition_iterations_{5};
    double neural_oracle_precondition_margin_{0.08};
    double neural_oracle_precondition_max_step_{0.35};
    double neural_oracle_neighbor_spread_{0.45};

    int a;
    //
    double dist0_, swarm_clearance_; // safe distance
    double max_vel_, max_acc_;       // dynamic limits

    int variable_num_;              // optimization variables
    int iter_num_;                  // iteration of the solver
    int direct_neural_rebound_round_{0};
    int direct_neural_solver_retry_level_{0};
    Eigen::VectorXd best_variable_; //
    double min_cost_;               //

    Eigen::Vector3d local_target_pt_; 

#define INIT_min_ellip_dist_ 123456789.0123456789
    double min_ellip_dist_;

    ControlPoints cps_;

    struct NeuralObstacleSample
    {
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW
      Eigen::Vector3d query_point;
      Eigen::Vector3d boundary_point;
      Eigen::Vector3d direction;
      double clearance;
      double support{1.0};
      double penalty;
      double weight_scale{1.0};
      int control_point_index{-1};
    };

    std::vector<NeuralObstacleSample, Eigen::aligned_allocator<NeuralObstacleSample>> neural_obstacle_samples_;
    bool neural_obstacle_constraints_ready_{false};
    std::unique_ptr<NeuralFieldRuntime> neural_field_runtime_;
    Eigen::Vector3d direct_neural_world_position_{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond direct_neural_world_orientation_{Eigen::Quaterniond::Identity()};
    bool direct_neural_pose_ready_{false};
    mutable bool direct_neural_last_eval_active_{false};
    mutable int direct_neural_last_active_sample_count_{0};
    mutable double direct_neural_last_min_distance_{std::numeric_limits<double>::infinity()};
    mutable double direct_neural_last_mean_support_{1.0};
    mutable double direct_neural_last_mean_traj_weight_{0.0};
    mutable double direct_neural_last_raw_traj_weight_sum_{0.0};

    /* cost function */
    /* calculate each part of cost function with control points q as input */

    static double costFunction(const std::vector<double> &x, std::vector<double> &grad, void *func_data);
    void combineCost(const std::vector<double> &x, vector<double> &grad, double &cost);

    // q contains all control points
    void calcSmoothnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient, bool falg_use_jerk = true);
    void calcFeasibilityCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcTerminalCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcDistanceCostRebound(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient, int iter_num, double smoothness_cost);
    bool calcDirectNeuralObstacleCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient) const;
    double directNeuralActivationScale(int iter_num) const;
    void calcNeuralGuidanceCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcMovingObjCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcSwarmCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    void calcFitnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
    bool check_collision_and_rebound(void);

    static int earlyExit(void *func_data, const double *x, const double *g, const double fx, const double xnorm, const double gnorm, const double step, int n, int k, int ls);
    static double reboundStepBound(void *func_data, const double *xp, const double *d, const int n);
    static double costFunctionRebound(void *func_data, const double *x, double *grad, const int n);
    static double costFunctionRefine(void *func_data, const double *x, double *grad, const int n);

    bool rebound_optimize(double &final_cost);
    bool refine_optimize();
    void combineCostRebound(const double *x, double *grad, double &f_combine, const int n);
    void combineCostRefine(const double *x, double *grad, double &f_combine, const int n);
    const NeuralObstacleSample *selectNeuralObstacleSample(const Eigen::Vector3d &ctrl_point, int local_control_point_index) const;
    bool assignNeuralObstacleConstraints(const Eigen::MatrixXd &points, std::vector<std::pair<int, int>> *violating_segments = nullptr);
    bool preconditionNeuralTrajectory(Eigen::MatrixXd &points);
    bool evaluateNeuralTrajectoryPenetration(const Eigen::MatrixXd &points,
                                            bool *near_start_penetration = nullptr,
                                            double *violation_time = nullptr,
                                            double *violation_signed_distance = nullptr,
                                            double *violation_required_clearance = nullptr,
                                            int *violation_local_control_point_index = nullptr,
                                            int *violation_sample_control_point_index = nullptr) const;

    /* for benckmark evaluation only */
  public:
    typedef unique_ptr<BsplineOptimizer> Ptr;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

} // namespace ego_planner
#endif

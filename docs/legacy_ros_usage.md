# Legacy ROS Usage

This is the original quick-start note for the ROS2 planner workspace.

## 1. Required Libraries

- `vtk`
- `PCL`

## 2. Prerequisites

The original workspace note recommends switching ROS2 middleware from FastDDS to CycloneDDS to reduce runtime lag.

### 2.1 Install CycloneDDS

```bash
sudo apt install ros-humble-rmw-cyclonedds-cpp
```

### 2.2 Change the default DDS

```bash
echo "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" >> ~/.bashrc
source ~/.bashrc
```

### 2.3 Verify the change

```bash
ros2 doctor --report | grep "RMW middleware"
```

If the output shows `rmw_cyclonedds_cpp`, the change is active.

## 3. Running the Code

### 3.1 Launch RViz

```bash
ros2 launch ego_planner rviz.launch.py
```

### 3.2 Run the planner

Single drone:

```bash
ros2 launch ego_planner single_run_in_sim.launch.py
```

Swarm:

```bash
ros2 launch ego_planner swarm.launch.py
```

Large swarm:

```bash
ros2 launch ego_planner swarm_large.launch.py
```

Optional parameters:

- `use_mockamap`: use mockamap instead of the random forest map generator
- `use_dynamic`: enable dynamic constraints

```bash
ros2 launch ego_planner single_run_in_sim.launch.py use_mockamap:=True use_dynamic:=False
```

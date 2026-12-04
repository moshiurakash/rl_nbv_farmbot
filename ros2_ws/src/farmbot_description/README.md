# FarmBot starter for ROS 2 Jazzy + Gazebo Harmonic

## Install / build
Unzip into your home directory so you have ~/farmbot_ws/src/farmbot_description.
In a terminal where `ros2` already works:

```bash
cd ~/farmbot_ws
colcon build --symlink-install
source install/setup.zsh
```
If your shell is bash, use `source install/setup.bash`.

## Stage 1: move 3 axes in RViz (kinematic preview)

```bash
ros2 launch farmbot_description display.launch.py
```
In RViz, add `RobotModel`, expand it and set `Description Source` to `Topic`, topic `/robot_description`, and set `Fixed Frame` to `base_link`. Move the X/Y/Z sliders in the joint_state_publisher_gui window.

## Stage 2: spawn model into Gazebo (geometry + physics, not yet controlled)

```bash
ros2 launch farmbot_description gazebo.launch.py
```
This is a FIRST spawn test, not a working gazebo joint controller. The default physics may cause the gantry to move / fall because it has no motor constraint or world anchoring yet. Next milestone: anchor base to world, add `gz_ros2_control` or suitable Gazebo joint-position systems and a ROS bridge, and command actual motorized joints. Availability of `gz_ros2_control` on macOS should be checked separately.

Model dimensions are illustrative, not official FarmBot measurements. Three prismatic joints x_axis (0-2m), y_axis (0-1m), z_axis (0-0.4m, downwards).

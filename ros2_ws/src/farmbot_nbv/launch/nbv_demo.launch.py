"""
RL next-best-view demo on the FarmBot, in RViz.

    ros2 launch farmbot_nbv nbv_demo.launch.py
    ros2 launch farmbot_nbv nbv_demo.launch.py rollout:=/full/path/to/farmbot_low_rl.npz rate:=5.0

Starts robot_state_publisher (FarmBot + pan-tilt + depth camera model), the rollout player
(publishes joint states + markers) and RViz with a ready-made view.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('farmbot_nbv')
    with open(os.path.join(share, 'urdf', 'farmbot_nbv.urdf'), 'r', encoding='utf-8') as f:
        robot_description = f.read()
    return LaunchDescription([
        DeclareLaunchArgument('rollout', default_value=os.path.join(share, 'rollouts', 'demo.npz'),
                              description='episode file from nbv_rl/tools/export_rollout.py'),
        DeclareLaunchArgument('rate', default_value='3.0', description='RL steps per second'),
        DeclareLaunchArgument('loop', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}], output='screen'),
        Node(package='farmbot_nbv', executable='rollout_player', output='screen',
             parameters=[{'rollout': LaunchConfiguration('rollout'),
                          'rate': LaunchConfiguration('rate'),
                          'loop': LaunchConfiguration('loop')}]),
        Node(package='rviz2', executable='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'rviz', 'nbv_demo.rviz')]),
    ])

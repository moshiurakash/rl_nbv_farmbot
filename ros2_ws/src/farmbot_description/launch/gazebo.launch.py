from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    gz_share = get_package_share_directory('ros_gz_sim')
    model = os.path.join(get_package_share_directory('farmbot_description'), 'urdf', 'farmbot.urdf')
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(gz_share, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': '-r empty.sdf'}.items()),
        TimerAction(period=4.0, actions=[
            Node(package='ros_gz_sim', executable='create',
                 arguments=['-world', 'empty', '-file', model, '-name', 'farmbot', '-z', '0.0'],
                 output='screen')
        ])
    ])

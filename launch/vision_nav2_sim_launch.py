import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg = get_package_share_directory('rama_navigation')
    gui = DeclareLaunchArgument('gui', default_value='false')
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(pkg, 'launch', 'sim_launch.py')]),
        launch_arguments={'gui': LaunchConfiguration('gui')}.items()
    )
    relay = Node(
        package='rama_navigation',
        executable='sim_topic_relay.py',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )
    slam = TimerAction(period=5.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')]),
        launch_arguments={'use_sim_time': 'true'}.items()
    )])
    nav2 = TimerAction(period=8.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('nav2_bringup'), 'launch', 'navigation_launch.py')]),
        launch_arguments={
            'use_sim_time': 'true',
            'params_file': os.path.join(pkg, 'config', 'nav2_params.yaml')
        }.items()
    )])
    follow = TimerAction(period=13.0, actions=[Node(
        package='rama_navigation',
        executable='human_follower_node.py',
        parameters=[{'use_sim_time': True, 'standoff_distance': 1.0}],
        output='screen'
    )])
    return LaunchDescription([gui, sim, relay, slam, nav2, follow])

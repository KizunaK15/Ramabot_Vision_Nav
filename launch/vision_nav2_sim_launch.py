import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share = get_package_share_directory('rama_navigation')
    gui_arg = DeclareLaunchArgument('gui', default_value='false')

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(pkg_share, 'launch', 'sim_launch.py')]),
        launch_arguments={'gui': LaunchConfiguration('gui')}.items()
    )

    sim_relay = Node(
        package='rama_navigation',
        executable='sim_topic_relay.py',
        name='sim_topic_relay',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    slam_launch = TimerAction(
        period=5.0,
        actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
                get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')]),
            launch_arguments={'use_sim_time': 'true'}.items()
        )]
    )

    nav2_launch = TimerAction(
        period=8.0,
        actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
                get_package_share_directory('nav2_bringup'), 'launch', 'navigation_launch.py')]),
            launch_arguments={
                'use_sim_time': 'true',
                'params_file': os.path.join(pkg_share, 'config', 'nav2_params.yaml')
            }.items()
        )]
    )

    human_follower = TimerAction(
        period=13.0,
        actions=[Node(
            package='rama_navigation',
            executable='human_follower_node.py',
            name='human_follower_node',
            output='screen',
            parameters=[{'use_sim_time': True, 'standoff_distance': 1.0, 'replan_threshold': 0.35, 'enabled': True}]
        )]
    )

    return LaunchDescription([gui_arg, sim_launch, sim_relay, slam_launch, nav2_launch, human_follower])

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('rama_navigation')
    pkg_nav2 = get_package_share_directory('nav2_bringup')
    pkg_slam = get_package_share_directory('slam_toolbox')
    pkg_rs = get_package_share_directory('realsense2_camera')

    slam_params = os.path.join(pkg_share, 'config', 'slam_online_params.yaml')
    nav2_params = os.path.join(pkg_share, 'config', 'nav2_vision_params.yaml')

    m5_port = LaunchConfiguration('m5_port')
    lidar_port = LaunchConfiguration('lidar_port')

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'robot_bringup_launch.py')
        ),
        launch_arguments={
            'm5_port': m5_port,
            'lidar_port': lidar_port,
        }.items()
    )

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_rs, 'launch', 'rs_launch.py')
        ),
        launch_arguments={
            'align_depth.enable': 'true',
            'pointcloud.enable': 'false',
            'pointcloud.stream_filter': '0',
            'decimation_filter.enable': 'true',
            'decimation_filter.filter_magnitude': '4',
            'rgb_camera.color_profile': '640x480x15',
            'depth_module.depth_profile': '640x480x15',
        }.items()
    )

    slam = TimerAction(
        period=3.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_slam, 'launch', 'online_async_launch.py')
                ),
                launch_arguments={
                    'slam_params_file': slam_params,
                    'use_sim_time': 'false',
                }.items()
            )
        ]
    )

    nav2 = TimerAction(
        period=6.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_nav2, 'launch', 'navigation_launch.py')
                ),
                launch_arguments={
                    'use_sim_time': 'false',
                    'params_file': nav2_params,
                    'autostart': 'true',
                }.items()
            )
        ]
    )

    detector = TimerAction(
        period=8.0,
        actions=[
            Node(
                package='rama_navigation',
                executable='human_detector_node.py',
                name='human_detector_node',
                output='screen',
            )
        ]
    )

    follower = TimerAction(
        period=9.0,
        actions=[
            Node(
                package='rama_navigation',
                executable='hybrid_vision_nav2_follower.py',
                name='hybrid_vision_nav2_follower',
                output='screen',
            )
        ]
    )

    dashboard = TimerAction(
        period=10.0,
        condition=IfCondition(LaunchConfiguration('enable_dashboard')),
        actions=[
            Node(
                package='rama_navigation',
                executable='room_nav_dashboard.py',
                name='room_nav_dashboard',
                arguments=['--host', '0.0.0.0', '--port', '8080', '--auto-cert'],
                output='screen',
            )
        ]
    )

    return LaunchDescription([
        DeclareLaunchArgument('m5_port', default_value='/dev/m5stack'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/rplidar'),
        DeclareLaunchArgument('enable_dashboard', default_value='false'),
        bringup,
        realsense,
        slam,
        nav2,
        detector,
        follower,
        dashboard,
    ])

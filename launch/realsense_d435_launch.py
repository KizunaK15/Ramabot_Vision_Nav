import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    enable_follower_arg = DeclareLaunchArgument(
        'enable_follower',
        default_value='false',
        description='Set true untuk mengaktifkan human_follower_node (mengirim /cmd_vel ke Nav2)'
    )

    rs_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(
                get_package_share_directory('realsense2_camera'),
                'launch',
                'rs_launch.py'
            )
        ]),
        launch_arguments={
            'camera_name': 'camera',
            'camera_namespace': '/',
            'enable_color': 'true',
            'enable_depth': 'true',
            'align_depth.enable': 'true',
            'pointcloud.enable': 'false',
            'rgb_camera.color_profile': '424x240x15',
            'depth_module.depth_profile': '424x240x15',
            'spatial_filter.enable': 'true',
            'temporal_filter.enable': 'true',
            'publish_tf': 'false'
        }.items()
    )

    human_detector = Node(
        package='rama_navigation',
        executable='human_detector_node.py',
        name='human_detector_node',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            'min_distance': 0.50,
            'max_distance': 3.50,
            'min_height': 0.35,
            'max_height': 1.65
        }]
    )

    human_follower = Node(
        package='rama_navigation',
        executable='human_follower_node.py',
        name='human_follower_node',
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_follower')),
        parameters=[{'use_sim_time': False}]
    )

    return LaunchDescription([
        enable_follower_arg,
        rs_launch,
        human_detector,
        human_follower
    ])

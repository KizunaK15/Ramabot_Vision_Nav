from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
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
            'camera_namespace': '',
            'enable_color': 'true',
            'enable_depth': 'true',
            'align_depth.enable': 'true',
            'pointcloud.enable': 'true',
            'rgb_camera.profile': '640x480x15',
            'depth_module.profile': '640x480x15',
            'publish_tf': 'true'
        }.items()
    )

    human_detector = Node(
        package='rama_navigation',
        executable='human_detector_node.py',
        name='human_detector_node',
        output='screen',
        parameters=[{'use_sim_time': False}]
    )

    human_follower = Node(
        package='rama_navigation',
        executable='human_follower_node.py',
        name='human_follower_node',
        output='screen',
        parameters=[{'use_sim_time': False}]
    )

    return LaunchDescription([
        rs_launch,
        human_detector,
        human_follower
    ])

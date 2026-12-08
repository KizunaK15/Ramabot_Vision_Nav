import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share = get_package_share_directory('rama_navigation')
    pkg_rs = get_package_share_directory('realsense2_camera')
    pkg_sllidar = get_package_share_directory('sllidar_ros2')
    robot_desc = xacro.process_file(os.path.join(pkg_share, 'urdf', 'robot.urdf.xacro'), mappings={'use_ros2_control': 'false'}).toxml()
    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen', parameters=[{'robot_description': robot_desc, 'use_sim_time': False}])
    odom = Node(package='rama_navigation', executable='mapping_odom_bridge.py', name='mapping_odom_bridge', output='screen', parameters=[{'serial_port': LaunchConfiguration('m5_port'), 'baud_rate': 115200, 'odom_frame': 'odom', 'base_frame': 'base_footprint', 'invert_yaw': LaunchConfiguration('invert_yaw'), 'yaw_scale': 1.0, 'use_sim_time': False}])
    sllidar = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(pkg_sllidar, 'launch', 'sllidar_a2m8_launch.py')), launch_arguments={'serial_port': LaunchConfiguration('lidar_port'), 'serial_baudrate': '115200', 'frame_id': 'laser_frame', 'inverted': 'false', 'angle_compensate': 'true', 'scan_mode': 'Sensitivity', 'topic_name': '/scan_raw'}.items())
    scan_filter = Node(package='rama_navigation', executable='scan_body_filter.py', name='scan_body_filter', output='screen', parameters=[{'half_x': 0.30, 'half_y': 0.265, 'use_sim_time': False}])
    realsense = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(pkg_rs, 'launch', 'rs_launch.py')), launch_arguments={'align_depth.enable': 'true', 'pointcloud.enable': 'false', 'rgb_camera.color_profile': '640x480x15', 'depth_module.depth_profile': '640x480x15'}.items())
    detector = TimerAction(period=2.5, actions=[Node(package='rama_navigation', executable='human_detector_node.py', name='human_detector_node', output='screen')])
    follower = TimerAction(period=3.5, actions=[Node(package='rama_navigation', executable='baseline_lidar_follower.py', name='baseline_lidar_follower', output='screen')])
    foxglove = Node(package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge', condition=IfCondition(LaunchConfiguration('enable_foxglove')), output='screen', parameters=[{'port': 8765, 'address': '0.0.0.0', 'use_sim_time': False}])
    return LaunchDescription([DeclareLaunchArgument('m5_port', default_value='/dev/m5stack'), DeclareLaunchArgument('lidar_port', default_value='/dev/rplidar'), DeclareLaunchArgument('invert_yaw', default_value='false'), DeclareLaunchArgument('enable_foxglove', default_value='true'), rsp, odom, sllidar, scan_filter, realsense, detector, follower, foxglove])

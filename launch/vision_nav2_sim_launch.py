import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_name = 'rama_navigation'
    pkg_share = get_package_share_directory(pkg_name)

    gui_arg = DeclareLaunchArgument(
        'gui',
        default_value='false',
        description='Jalankan Gazebo GUI (false disarankan di WSL)'
    )

    # 1. Jalankan simulasi Gazebo + Robot + Kamera D435 + Manusia + Human Detector
    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(pkg_share, 'launch', 'sim_launch.py')
        ]),
        launch_arguments={'gui': LaunchConfiguration('gui')}.items()
    )

    # 2. Relay odometri dari diff_drive_controller ke /odom & /cmd_vel untuk simulasi tanpa M5Stack fisik
    odom_relay = Node(
        package='topic_tools',
        executable='relay',
        name='sim_odom_relay',
        arguments=['/diff_cont/odom', '/odom'],
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    cmd_vel_relay = Node(
        package='topic_tools',
        executable='relay',
        name='sim_cmd_vel_relay',
        arguments=['/cmd_vel', '/diff_cont/cmd_vel_unstamped'],
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    # 3. Jalankan SLAM Toolbox (online_async) untuk membangun map & transformasi map -> odom
    slam_launch = TimerAction(
        period=5.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([
                    os.path.join(
                        get_package_share_directory('slam_toolbox'),
                        'launch',
                        'online_async_launch.py'
                    )
                ]),
                launch_arguments={'use_sim_time': 'true'}.items()
            )
        ]
    )

    # 4. Jalankan Nav2 Navigation Stack dengan VoxelLayer (RPLIDAR + RealSense D435)
    nav2_params = os.path.join(pkg_share, 'config', 'nav2_params.yaml')
    nav2_launch = TimerAction(
        period=8.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([
                    os.path.join(
                        get_package_share_directory('nav2_bringup'),
                        'launch',
                        'navigation_launch.py'
                    )
                ]),
                launch_arguments={
                    'use_sim_time': 'true',
                    'params_file': nav2_params
                }.items()
            )
        ]
    )

    # 5. Jalankan Human Follower Node (aktif setelah Nav2 siap pada detik ke-13)
    human_follower = TimerAction(
        period=13.0,
        actions=[
            Node(
                package='rama_navigation',
                executable='human_follower_node.py',
                name='human_follower_node',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'standoff_distance': 1.0,
                    'replan_threshold': 0.35,
                    'enabled': True
                }]
            )
        ]
    )

    return LaunchDescription([
        gui_arg,
        sim_launch,
        odom_relay,
        cmd_vel_relay,
        slam_launch,
        nav2_launch,
        human_follower
    ])

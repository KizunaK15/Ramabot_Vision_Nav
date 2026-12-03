import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'rama_navigation'
    pkg_share = get_package_share_directory(pkg_name)
    install_share_dir = os.path.dirname(pkg_share)
    world_file = os.path.join(pkg_share, 'worlds', 'mapping_room.world')

    gui_arg = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Buka Gazebo GUI (gzclient)'
    )

    gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH',
        value=[install_share_dir, ':', os.path.expanduser('~/.gazebo/models'), ':', os.environ.get('GAZEBO_MODEL_PATH', '')]
    )

    # Cegah Gazebo freeze saat mencari model ke server online
    disable_online_db = SetEnvironmentVariable(
        name='GAZEBO_MODEL_DATABASE_URI',
        value=''
    )

    xacro_file = os.path.join(pkg_share, 'urdf', 'robot.urdf.xacro')
    robot_description_config = xacro.process_file(xacro_file)
    params = {'robot_description': robot_description_config.toxml(), 'use_sim_time': True}

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[params]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')]),
        launch_arguments={
            'world': world_file,
            'gui': LaunchConfiguration('gui')
        }.items()
    )

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'rama_navigation', '-z', '0.02'],
        output='screen'
    )

    # Spawn model manusia 2.2 meter di depan RAMABOT menghadap ke kamera D435
    spawn_human = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                arguments=[
                    '-database', 'person_standing',
                    '-entity', 'patient_human',
                    '-x', '2.6', '-y', '0.0', '-z', '0.0', '-Y', '1.5708'
                ],
                output='screen'
            )
        ]
    )

    joint_broad_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_broad', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    diff_drive_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['diff_cont', '--controller-manager', '/controller_manager'],
        output='screen'
    )

    mcu_odom_node = Node(
        package='rama_navigation',
        executable='mcu_odometry_node.py',
        name='mcu_odometry_node',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    human_detector_node = Node(
        package='rama_navigation',
        executable='human_detector_node.py',
        name='human_detector_node',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    delay_joint_broad = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[joint_broad_spawner],
        )
    )

    delay_diff_drive = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_broad_spawner,
            on_exit=[diff_drive_spawner, mcu_odom_node, human_detector_node],
        )
    )

    return LaunchDescription([
        gui_arg,
        gazebo_model_path,
        disable_online_db,
        node_robot_state_publisher,
        gazebo,
        spawn_entity,
        spawn_human,
        delay_joint_broad,
        delay_diff_drive
    ])

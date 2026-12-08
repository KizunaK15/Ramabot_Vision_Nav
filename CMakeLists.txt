cmake_minimum_required(VERSION 3.8)
project(rama_navigation)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch maps meshes urdf worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/mapping_odom_bridge.py
    scripts/scan_body_filter.py
    scripts/mcu_odometry_node.py
    scripts/human_detector_node.py
    scripts/room_nav_dashboard.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()

install(PROGRAMS scripts/sim_topic_relay.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/human_follower_node.py
  scripts/vision_direct_follower.py
  scripts/baseline_lidar_follower.py
  scripts/hybrid_vision_nav2_follower.py
  scripts/vision_eval_logger.py DESTINATION lib/${PROJECT_NAME})

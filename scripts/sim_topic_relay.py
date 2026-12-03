#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

rclpy.init()
n = Node('sim_topic_relay')
po = n.create_publisher(Odometry, '/odom', 10)
pc = n.create_publisher(Twist, '/diff_cont/cmd_vel_unstamped', 10)
n.create_subscription(Odometry, '/diff_cont/odom', po.publish, 10)
n.create_subscription(Twist, '/cmd_vel', pc.publish, 10)
rclpy.spin(n)

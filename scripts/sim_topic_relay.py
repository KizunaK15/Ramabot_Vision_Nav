#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

class SimTopicRelay(Node):
    def __init__(self):
        super().__init__('sim_topic_relay')
        po = self.create_publisher(Odometry, '/odom', 10)
        pc = self.create_publisher(Twist, '/diff_cont/cmd_vel_unstamped', 10)
        self.create_subscription(Odometry, '/diff_cont/odom', po.publish, 10)
        self.create_subscription(Twist, '/cmd_vel', pc.publish, 10)

def main():
    rclpy.init()
    node = SimTopicRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()

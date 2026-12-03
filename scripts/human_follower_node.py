#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import tf2_ros
import tf2_geometry_msgs

class HumanFollower(Node):
    def __init__(self):
        super().__init__('human_follower_node')
        self.standoff = self.declare_parameter('standoff_distance', 1.0).value
        self.enabled = True
        self.last_goal = None
        self.tf_buf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf_buf, self)
        self.cli = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.create_subscription(Bool, '/vision/follow_enable', self.toggle_cb, 10)
        self.create_subscription(PoseStamped, '/human_detection/target_pose', self.cb, 10)
        self.get_logger().info('Human Follower Node aktif (standoff: 1.0m). Menunggu deteksi...')

    def toggle_cb(self, msg):
        self.enabled = msg.data
        self.get_logger().info(f'Mode mengikuti manusia: {"AKTIF" if self.enabled else "NONAKTIF"}')
        if not self.enabled:
            self.last_goal = None

    def cb(self, msg):
        if not self.enabled or not self.cli.server_is_ready():
            return
        try:
            tf = self.tf_buf.lookup_transform('map', msg.header.frame_id, rclpy.time.Time())
            hp = tf2_geometry_msgs.do_transform_pose_stamped(msg, tf)
            rt = self.tf_buf.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            rx, ry = rt.transform.translation.x, rt.transform.translation.y
            hx, hy = hp.pose.position.x, hp.pose.position.y
            dx, dy = hx - rx, hy - ry
            d = math.hypot(dx, dy)
            if d <= self.standoff + 0.15:
                return
            gx, gy = hx - (dx / d) * self.standoff, hy - (dy / d) * self.standoff
            if self.last_goal and math.hypot(gx - self.last_goal[0], gy - self.last_goal[1]) < 0.60:
                return
            self.last_goal = (gx, gy)
            yaw = math.atan2(dy, dx)
            g = NavigateToPose.Goal()
            g.pose.header.frame_id = 'map'
            g.pose.header.stamp = self.get_clock().now().to_msg()
            g.pose.pose.position.x, g.pose.pose.position.y = gx, gy
            g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
            self.cli.send_goal_async(g)
            self.get_logger().info(f'Nav2 Goal dikirim menuju manusia: map({gx:.2f}, {gy:.2f})')
        except Exception as e:
            self.get_logger().warn(f'TF/Goal skip: {e}', throttle_duration_sec=2.0)

def main():
    rclpy.init()
    node = HumanFollower()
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

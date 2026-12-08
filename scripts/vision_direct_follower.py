#!/usr/bin/env python3
import math
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from geometry_msgs.msg import PoseStamped, PointStamped, Twist
import tf2_ros
from tf2_geometry_msgs import do_transform_point


class VisionDirectFollower(Node):
    def __init__(self):
        super().__init__('vision_direct_follower')
        self.robot_frame = self.declare_parameter('robot_frame', 'base_footprint').value
        self.d_standoff = float(self.declare_parameter('standoff_distance', 1.15).value)
        self.dist_db = float(self.declare_parameter('distance_deadband', 0.12).value)
        self.yaw_db = float(self.declare_parameter('yaw_deadband', 0.08).value)
        self.kp_lin = float(self.declare_parameter('kp_linear', 0.55).value)
        self.kp_ang = float(self.declare_parameter('kp_angular', 1.35).value)
        self.max_lin = float(self.declare_parameter('max_linear_vel', 0.35).value)
        self.max_rev = float(self.declare_parameter('max_reverse_vel', -0.15).value)
        self.max_ang = float(self.declare_parameter('max_angular_vel', 0.85).value)
        self.acc_lin = float(self.declare_parameter('max_linear_accel', 0.60).value)
        self.acc_ang = float(self.declare_parameter('max_angular_accel', 1.50).value)
        self.timeout = float(self.declare_parameter('target_timeout', 0.8).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.sub_target = self.create_subscription(
            PoseStamped, '/human_detection/target_pose', self.target_cb, 10
        )
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.latest_msg = None
        self.last_rx = None
        self.dist_hist = deque(maxlen=5)
        self.yaw_hist = deque(maxlen=3)
        self.prev_v = 0.0
        self.prev_w = 0.0
        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.loop)
        self.get_logger().info('VisionDirectFollower (Baseline) aktif @ 20Hz.')

    def target_cb(self, msg: PoseStamped):
        self.latest_msg = msg
        self.last_rx = self.get_clock().now()

    def to_robot(self, msg: PoseStamped):
        pt = PointStamped()
        pt.header = msg.header
        pt.point = msg.pose.position
        try:
            tf = self.tf_buffer.lookup_transform(
                self.robot_frame, pt.header.frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            res = do_transform_point(pt, tf)
            return res.point.x, res.point.y
        except Exception:
            return None

    @staticmethod
    def slew(target: float, cur: float, rate: float, dt: float) -> float:
        d = max(-rate * dt, min(rate * dt, target - cur))
        return cur + d

    def pub_vel(self, tv: float, tw: float):
        self.prev_v = self.slew(tv, self.prev_v, self.acc_lin, self.dt)
        self.prev_w = self.slew(tw, self.prev_w, self.acc_ang, self.dt)
        cmd = Twist()
        cmd.linear.x = float(self.prev_v)
        cmd.angular.z = float(self.prev_w)
        self.pub_cmd.publish(cmd)

    def loop(self):
        now = self.get_clock().now()
        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            self.dist_hist.clear()
            self.yaw_hist.clear()
            self.pub_vel(0.0, 0.0)
            return

        xy = self.to_robot(self.latest_msg)
        if xy is None:
            self.pub_vel(0.0, 0.0)
            return

        self.dist_hist.append(math.hypot(xy[0], xy[1]))
        self.yaw_hist.append(math.atan2(xy[1], xy[0]))
        dist = sorted(self.dist_hist)[len(self.dist_hist) // 2]
        yaw_err = sorted(self.yaw_hist)[len(self.yaw_hist) // 2]

        tw = 0.0 if abs(yaw_err) <= self.yaw_db else max(-self.max_ang, min(self.max_ang, self.kp_ang * yaw_err))
        d_err = dist - self.d_standoff
        if abs(d_err) <= self.dist_db:
            tv = 0.0
        elif d_err > 0.0:
            turn_scale = max(0.25, math.cos(min(abs(yaw_err), math.pi / 2.0)))
            tv = min(self.max_lin, self.kp_lin * d_err * turn_scale)
        else:
            tv = max(self.max_rev, self.kp_lin * d_err)

        self.pub_vel(tv, tw)
        self.get_logger().info(
            f'[BASELINE] dist={dist:.2f}m | yaw={math.degrees(yaw_err):.1f}deg | v={self.prev_v:.2f} | w={self.prev_w:.2f}',
            throttle_duration_sec=0.5
        )


def main(args=None):
    rclpy.init(args=args)
    node = VisionDirectFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

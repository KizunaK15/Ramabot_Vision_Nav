#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped, PointStamped, Twist
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

import tf2_ros
from tf2_geometry_msgs import do_transform_point


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class HumanNav2Follower(Node):
    def __init__(self):
        super().__init__('human_follower_node')

        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('standoff_distance', 1.15)
        self.declare_parameter('resume_hysteresis', 0.15)
        self.declare_parameter('goal_update_threshold', 0.30)
        self.declare_parameter('min_send_interval', 0.75)
        self.declare_parameter('abort_cooldown', 1.2)
        self.declare_parameter('target_timeout', 1.5)
        self.declare_parameter('yaw_kp', 1.4)
        self.declare_parameter('max_align_vel', 0.80)
        self.declare_parameter('yaw_deadband', 0.10)

        self.global_frame = self.get_parameter('global_frame').value
        self.robot_frame = self.get_parameter('robot_frame').value
        self.d_standoff = self.get_parameter('standoff_distance').value
        self.resume_hyst = self.get_parameter('resume_hysteresis').value
        self.update_thresh = self.get_parameter('goal_update_threshold').value
        self.min_interval = self.get_parameter('min_send_interval').value
        self.abort_cooldown = self.get_parameter('abort_cooldown').value
        self.target_timeout = self.get_parameter('target_timeout').value
        self.yaw_kp = self.get_parameter('yaw_kp').value
        self.max_align_vel = self.get_parameter('max_align_vel').value
        self.yaw_deadband = self.get_parameter('yaw_deadband').value

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.sub_target = self.create_subscription(
            PoseStamped, '/human_detection/target_pose', self.target_callback, 10
        )
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)

        self.latest_target_msg = None
        self.last_rx_time = None
        self.last_sent_goal_xy = None
        self.last_send_time = self.get_clock().now()
        self.last_abort_time = None
        self.current_goal_handle = None
        self.goal_active = False
        self.in_standoff_zone = False
        self.pose_rx_count = 0

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info(
            f'HumanNav2Follower responsif aktif (standoff={self.d_standoff}m, '
            f'shift={self.update_thresh}m, interval={self.min_interval}s).'
        )

    def target_callback(self, msg: PoseStamped):
        self.latest_target_msg = msg
        self.last_rx_time = self.get_clock().now()
        self.pose_rx_count += 1

    def get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time(), timeout=Duration(seconds=0.1)
            )
            q = tf.transform.rotation
            ryaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            return tf.transform.translation.x, tf.transform.translation.y, ryaw
        except Exception:
            return None

    def transform_target(self, pose_msg: PoseStamped):
        pt = PointStamped()
        pt.header = pose_msg.header
        pt.point = pose_msg.pose.position
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, pt.header.frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.1)
            )
            pt_g = do_transform_point(pt, tf)
            return pt_g.point.x, pt_g.point.y
        except Exception:
            return None

    def compute_standoff_goal(self, rx: float, ry: float, hx: float, hy: float):
        dx = hx - rx
        dy = hy - ry
        dist = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        ratio = max(0.0, (dist - self.d_standoff) / max(dist, 1e-3))
        gx = rx + dx * ratio
        gy = ry + dy * ratio

        goal = PoseStamped()
        goal.header.frame_id = self.global_frame
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = gx
        goal.pose.position.y = gy
        goal.pose.orientation.z = math.sin(yaw * 0.5)
        goal.pose.orientation.w = math.cos(yaw * 0.5)
        return goal, dist, yaw

    def publish_stop(self):
        self.pub_cmd_vel.publish(Twist())

    def send_nav2_goal(self, goal_pose: PoseStamped):
        if not self.nav_client.server_is_ready():
            return
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = goal_pose
        self.last_sent_goal_xy = (goal_pose.pose.position.x, goal_pose.pose.position.y)
        self.last_send_time = self.get_clock().now()
        fut = self.nav_client.send_goal_async(goal_msg)
        fut.add_done_callback(self.goal_response_cb)

    def goal_response_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.goal_active = False
            return
        self.current_goal_handle = handle
        self.goal_active = True
        handle.get_result_async().add_done_callback(self.goal_result_cb)

    def goal_result_cb(self, future):
        status = future.result().status
        self.goal_active = False
        if status == GoalStatus.STATUS_ABORTED:
            self.last_abort_time = self.get_clock().now()
            self.get_logger().warn('[NAV2_ABORTED] Jalur terblokir -> jeda 1.2s sebelum coba ulang.')

    def cancel_active_goal(self, reason: str):
        if self.goal_active and self.current_goal_handle is not None:
            self.current_goal_handle.cancel_goal_async()
            self.goal_active = False
            self.last_sent_goal_xy = None
            self.get_logger().info(reason)

    def control_loop(self):
        now = self.get_clock().now()

        if self.last_rx_time is None or (now - self.last_rx_time).nanoseconds * 1e-9 > self.target_timeout:
            if self.goal_active or self.in_standoff_zone:
                self.cancel_active_goal('[NO_TARGET] Target hilang -> Goal dibatalkan.')
                self.publish_stop()
                self.in_standoff_zone = False
            return

        robot_pose = self.get_robot_pose()
        human_xy = self.transform_target(self.latest_target_msg)
        if robot_pose is None or human_xy is None:
            return

        rx, ry, ryaw = robot_pose
        goal_pose, dist, target_yaw = self.compute_standoff_goal(rx, ry, human_xy[0], human_xy[1])
        yaw_err = normalize_angle(target_yaw - ryaw)

        threshold_dist = (self.d_standoff + self.resume_hyst) if self.in_standoff_zone else self.d_standoff

        # 1. Mode Standoff (jarak dekat <= 1.15m): putar di tempat mengikuti arah target
        if dist <= threshold_dist:
            if not self.in_standoff_zone:
                self.cancel_active_goal(f'[STANDOFF_HOLD] Jarak {dist:.2f}m -> Putar menghadap target.')
                self.in_standoff_zone = True
            cmd = Twist()
            if abs(yaw_err) > self.yaw_deadband:
                cmd.angular.z = max(-self.max_align_vel, min(self.max_align_vel, self.yaw_kp * yaw_err))
            self.pub_cmd_vel.publish(cmd)
            return

        self.in_standoff_zone = False

        # 2. Fast-Turn Assist: jika sudut target > 35 derajat dan belum ada goal aktif, putar cepat dulu
        if not self.goal_active and abs(yaw_err) > 0.60:
            cmd = Twist()
            cmd.angular.z = max(-self.max_align_vel, min(self.max_align_vel, self.yaw_kp * yaw_err))
            self.pub_cmd_vel.publish(cmd)
            return

        # 3. Cooldown setelah aborted agar tidak spam Nav2 saat jalur terhalang
        if self.last_abort_time is not None:
            if (now - self.last_abort_time).nanoseconds * 1e-9 < self.abort_cooldown:
                return

        gx, gy = goal_pose.pose.position.x, goal_pose.pose.position.y
        elapsed = (now - self.last_send_time).nanoseconds * 1e-9
        if elapsed < self.min_interval:
            return

        if self.goal_active and self.last_sent_goal_xy is not None:
            shift = math.hypot(gx - self.last_sent_goal_xy[0], gy - self.last_sent_goal_xy[1])
            if shift < self.update_thresh:
                return

        self.send_nav2_goal(goal_pose)
        self.get_logger().info(
            f'[NAV2_GOAL] human=({human_xy[0]:.2f}, {human_xy[1]:.2f}) | goal=({gx:.2f}, {gy:.2f}) | dist={dist:.2f}m'
        )


def main(args=None):
    rclpy.init(args=args)
    node = HumanNav2Follower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

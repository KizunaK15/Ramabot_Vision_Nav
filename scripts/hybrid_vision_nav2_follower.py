#!/usr/bin/env python3
import math
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, PointStamped, Twist
from sensor_msgs.msg import LaserScan
from nav2_msgs.action import NavigateToPose
import tf2_ros
from tf2_geometry_msgs import do_transform_point


class HybridVisionNav2Follower(Node):
    def __init__(self):
        super().__init__('hybrid_vision_nav2_follower')
        self.global_frame = self.declare_parameter('global_frame', 'map').value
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

        self.obs_trigger_dist = float(self.declare_parameter('obs_trigger_dist', 0.95).value)
        self.obs_clear_dist = float(self.declare_parameter('obs_clear_dist', 1.10).value)
        self.obs_hard_stop_dist = float(self.declare_parameter('obs_hard_stop_dist', 0.48).value)
        self.obs_half_angle = math.radians(float(self.declare_parameter('obs_sector_deg', 50.0).value))
        self.target_mask_radius = float(self.declare_parameter('target_mask_radius', 0.40).value)
        self.clear_hold_sec = float(self.declare_parameter('clear_hold_sec', 0.8).value)
        self.goal_update_thresh = float(self.declare_parameter('goal_update_threshold', 0.45).value)
        self.min_send_interval = float(self.declare_parameter('min_send_interval', 1.2).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.sub_target = self.create_subscription(PoseStamped, '/human_detection/target_pose', self.target_cb, 10)
        self.sub_scan = self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.latest_msg = None
        self.last_rx = None
        self.latest_scan = None
        self.target_robot_xy = None
        self.dist_hist = deque(maxlen=5)
        self.yaw_hist = deque(maxlen=3)
        self.prev_v = 0.0
        self.prev_w = 0.0
        self.avoid_mode = False
        self.clear_since = None
        self.goal_active = False
        self.goal_seq = 0
        self.current_goal_handle = None
        self.last_sent_goal_xy = None
        self.last_send_time = self.get_clock().now()

        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.loop)
        self.get_logger().info('HybridVisionNav2Follower aktif @ 20Hz.')

    def target_cb(self, msg: PoseStamped):
        self.latest_msg = msg
        self.last_rx = self.get_clock().now()

    def scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def transform_point_to(self, msg: PoseStamped, target_frame: str):
        pt = PointStamped()
        pt.header = msg.header
        pt.point = msg.pose.position
        try:
            tf = self.tf_buffer.lookup_transform(
                target_frame, pt.header.frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            res = do_transform_point(pt, tf)
            return res.point.x, res.point.y
        except Exception:
            return None

    def get_robot_pose_map(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            q = tf.transform.rotation
            ryaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            return tf.transform.translation.x, tf.transform.translation.y, ryaw
        except Exception:
            return None

    def min_non_target_obstacle_dist(self) -> float:
        if self.latest_scan is None:
            return float('inf')
        scan = self.latest_scan
        min_d = float('inf')
        angle = scan.angle_min
        for r in scan.ranges:
            if math.isfinite(r) and scan.range_min <= r <= scan.range_max:
                xb = 0.275 - r * math.cos(angle)
                yb = r * math.sin(angle)
                dist_base = math.hypot(xb, yb)
                bearing = math.atan2(yb, xb)
                if xb > 0.15 and abs(bearing) <= self.obs_half_angle:
                    is_target = False
                    if self.target_robot_xy is not None:
                        tx, ty = self.target_robot_xy
                        if math.hypot(tx, ty) > 0.75 and math.hypot(xb - tx, yb - ty) <= self.target_mask_radius:
                            is_target = True
                    if not is_target and dist_base < min_d:
                        min_d = dist_base
            angle += scan.angle_increment
        return min_d

    @staticmethod
    def slew(target: float, cur: float, rate: float, dt: float) -> float:
        return cur + max(-rate * dt, min(rate * dt, target - cur))

    def pub_baseline_vel(self, tv: float, tw: float):
        self.prev_v = self.slew(tv, self.prev_v, self.acc_lin, self.dt)
        self.prev_w = self.slew(tw, self.prev_w, self.acc_ang, self.dt)
        cmd = Twist()
        cmd.linear.x = float(self.prev_v)
        cmd.angular.z = float(self.prev_w)
        self.pub_cmd.publish(cmd)

    def send_nav2_goal(self, gx: float, gy: float, yaw: float):
        if not self.nav_client.server_is_ready():
            return
        self.goal_seq += 1
        seq_id = self.goal_seq
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = self.global_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = gx
        goal_msg.pose.pose.position.y = gy
        goal_msg.pose.pose.orientation.z = math.sin(yaw * 0.5)
        goal_msg.pose.pose.orientation.w = math.cos(yaw * 0.5)
        self.last_sent_goal_xy = (gx, gy)
        self.last_send_time = self.get_clock().now()
        self.goal_active = True
        fut = self.nav_client.send_goal_async(goal_msg)
        fut.add_done_callback(lambda f, sid=seq_id: self.goal_response_cb(f, sid))

    def goal_response_cb(self, future, seq_id: int):
        if seq_id != self.goal_seq:
            return
        handle = future.result()
        if not handle.accepted:
            self.goal_active = False
            return
        self.current_goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f, sid=seq_id: self.goal_result_cb(f, sid))

    def goal_result_cb(self, future, seq_id: int):
        if seq_id == self.goal_seq:
            self.goal_active = False

    def cancel_nav2_goal(self):
        self.goal_seq += 1
        if self.goal_active and self.current_goal_handle is not None:
            self.current_goal_handle.cancel_goal_async()
        self.goal_active = False
        self.last_sent_goal_xy = None

    def loop(self):
        now = self.get_clock().now()
        if self.last_rx is None or (now - self.last_rx).nanoseconds * 1e-9 > self.timeout:
            if self.avoid_mode or self.goal_active:
                self.cancel_nav2_goal()
                self.avoid_mode = False
            self.dist_hist.clear()
            self.yaw_hist.clear()
            self.target_robot_xy = None
            self.pub_baseline_vel(0.0, 0.0)
            return

        xy_robot = self.transform_point_to(self.latest_msg, self.robot_frame)
        if xy_robot is None:
            if not self.avoid_mode:
                self.pub_baseline_vel(0.0, 0.0)
            return

        self.target_robot_xy = xy_robot
        self.dist_hist.append(math.hypot(xy_robot[0], xy_robot[1]))
        self.yaw_hist.append(math.atan2(xy_robot[1], xy_robot[0]))
        dist = sorted(self.dist_hist)[len(self.dist_hist) // 2]
        yaw_err = sorted(self.yaw_hist)[len(self.yaw_hist) // 2]
        min_obs = self.min_non_target_obstacle_dist()

        if not self.avoid_mode:
            if min_obs < self.obs_trigger_dist and min_obs < (dist - 0.15):
                self.avoid_mode = True
                self.clear_since = None
                self.get_logger().warn(f'[MODE -> NAV2_AVOID] obs={min_obs:.2f}m | target={dist:.2f}m')
        else:
            if min_obs > self.obs_clear_dist or dist <= (self.d_standoff + self.dist_db):
                if self.clear_since is None:
                    self.clear_since = now
                elif (now - self.clear_since).nanoseconds * 1e-9 >= self.clear_hold_sec:
                    self.cancel_nav2_goal()
                    self.avoid_mode = False
                    self.clear_since = None
                    self.get_logger().info(f'[MODE -> BASELINE] obs={min_obs:.2f}m')
            else:
                self.clear_since = None

        if not self.avoid_mode:
            tw = 0.0 if abs(yaw_err) <= self.yaw_db else max(-self.max_ang, min(self.max_ang, self.kp_ang * yaw_err))
            d_err = dist - self.d_standoff
            if abs(d_err) <= self.dist_db:
                tv = 0.0
            elif d_err > 0.0:
                turn_scale = max(0.25, math.cos(min(abs(yaw_err), math.pi / 2.0)))
                tv = min(self.max_lin, self.kp_lin * d_err * turn_scale)
            else:
                tv = max(self.max_rev, self.kp_lin * d_err)
            self.pub_baseline_vel(tv, tw)
            self.get_logger().info(
                f'[HYBRID:BASE] dist={dist:.2f}m | yaw={math.degrees(yaw_err):.1f}deg | obs={min_obs:.2f}m | v={self.prev_v:.2f} | w={self.prev_w:.2f}',
                throttle_duration_sec=0.5
            )
            return

        if min_obs <= self.obs_hard_stop_dist and not self.goal_active:
            self.pub_baseline_vel(0.0, 0.0)

        robot_map = self.get_robot_pose_map()
        human_map = self.transform_point_to(self.latest_msg, self.global_frame)
        if robot_map is None or human_map is None:
            return

        rx, ry, _ = robot_map
        hx, hy = human_map
        dx, dy = hx - rx, hy - ry
        d_map = math.hypot(dx, dy)
        goal_yaw = math.atan2(dy, dx)
        ratio = max(0.0, (d_map - self.d_standoff) / max(d_map, 1e-3))
        gx = rx + dx * ratio
        gy = ry + dy * ratio

        elapsed = (now - self.last_send_time).nanoseconds * 1e-9
        need_update = (
            not self.goal_active
            or self.last_sent_goal_xy is None
            or math.hypot(gx - self.last_sent_goal_xy[0], gy - self.last_sent_goal_xy[1]) >= self.goal_update_thresh
        )
        if elapsed >= self.min_send_interval and need_update:
            self.send_nav2_goal(gx, gy, goal_yaw)
            self.get_logger().info(f'[HYBRID:NAV2] goal=({gx:.2f}, {gy:.2f}) | dist={dist:.2f}m | obs={min_obs:.2f}m')


def main(args=None):
    rclpy.init(args=args)
    node = HybridVisionNav2Follower()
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

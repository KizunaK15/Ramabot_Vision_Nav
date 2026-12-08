#!/usr/bin/env python3
import math
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, PointStamped, Twist
from sensor_msgs.msg import LaserScan
import tf2_ros
from tf2_geometry_msgs import do_transform_point


class BaselineLidarFollower(Node):
    def __init__(self):
        super().__init__('baseline_lidar_follower')
        self.robot_frame = self.declare_parameter('robot_frame', 'base_footprint').value
        self.d_standoff = float(self.declare_parameter('standoff_distance', 1.10).value)
        self.dist_db = float(self.declare_parameter('distance_deadband', 0.15).value)
        self.yaw_db = float(self.declare_parameter('yaw_deadband', 0.08).value)

        # Gain konservatif untuk mencegah osilasi angular & motion blur
        self.kp_lin = float(self.declare_parameter('kp_linear', 0.50).value)
        self.kp_ang = float(self.declare_parameter('kp_angular', 0.95).value)
        self.max_lin = float(self.declare_parameter('max_linear_vel', 0.32).value)
        self.max_rev = float(self.declare_parameter('max_reverse_vel', -0.12).value)
        self.max_ang = float(self.declare_parameter('max_angular_vel', 0.65).value)
        self.acc_lin = float(self.declare_parameter('max_linear_accel', 0.65).value)
        self.acc_ang = float(self.declare_parameter('max_angular_accel', 1.40).value)

        # Dikalibrasi >1.5x latensi inferensi CPU YOLOv8n (300-550ms)
        self.hold_timeout = float(self.declare_parameter('hold_timeout', 0.75).value)
        self.timeout = float(self.declare_parameter('target_timeout', 1.80).value)

        # Geometri fisik RAMABOT V3 (57cm x 50cm)
        self.front_bumper_x = float(self.declare_parameter('front_bumper_x', 0.285).value)
        self.rear_bumper_x = float(self.declare_parameter('rear_bumper_x', -0.285).value)
        self.body_half_y = float(self.declare_parameter('body_half_y', 0.265).value)
        self.corridor_half_y = float(self.declare_parameter('corridor_half_y', 0.32).value)

        # Zona deselerasi longitudinal murni (tanpa membelokkan robot)
        self.bumper_slow_dist = float(self.declare_parameter('bumper_slow_dist', 0.95).value)
        self.bumper_stop_dist = float(self.declare_parameter('bumper_stop_dist', 0.35).value)
        self.rear_stop_dist = float(self.declare_parameter('rear_stop_dist', 0.35).value)
        self.target_mask_radius = float(self.declare_parameter('target_mask_radius', 0.45).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.sub_target = self.create_subscription(PoseStamped, '/human_detection/target_pose', self.target_cb, 10)
        self.sub_scan = self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.latest_msg = None
        self.last_rx = None
        self.latest_scan = None
        self.cached_laser_tf = None
        self.last_target_xy = None
        self.dist_hist = deque(maxlen=5)
        self.yaw_hist = deque(maxlen=4)

        self.last_tv = 0.0
        self.last_tw = 0.0
        self.prev_v = 0.0
        self.prev_w = 0.0
        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.loop)
        self.get_logger().info('BaselineLidarFollower aktif @ 20Hz (Pure Tracking + Longitudinal Safety Stop).')

    def target_cb(self, msg: PoseStamped):
        self.latest_msg = msg
        self.last_rx = self.get_clock().now()

    def scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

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

    def get_laser_pose_2d(self, scan_frame: str):
        if self.cached_laser_tf is not None:
            return self.cached_laser_tf
        try:
            tf = self.tf_buffer.lookup_transform(
                self.robot_frame, scan_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            tx = tf.transform.translation.x
            ty = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.cached_laser_tf = (tx, ty, math.cos(yaw), math.sin(yaw))
            return self.cached_laser_tf
        except Exception:
            return (0.275, 0.0, -1.0, 0.0)

    def get_corridor_clearance(self, target_xy):
        if self.latest_scan is None:
            return float('inf'), float('inf')
        scan = self.latest_scan
        lx, ly, cos_l, sin_l = self.get_laser_pose_2d(scan.header.frame_id)

        min_front_x = float('inf')
        min_rear_x = float('inf')
        angle = scan.angle_min

        for r in scan.ranges:
            if math.isfinite(r) and scan.range_min <= r <= scan.range_max:
                xl = r * math.cos(angle)
                yl = r * math.sin(angle)
                xb = lx + xl * cos_l - yl * sin_l
                yb = ly + xl * sin_l + yl * cos_l

                if abs(xb) <= (self.front_bumper_x + 0.015) and abs(yb) <= self.body_half_y:
                    angle += scan.angle_increment
                    continue

                if abs(yb) <= self.corridor_half_y:
                    if xb > self.front_bumper_x:
                        clear_x = xb - self.front_bumper_x
                        is_target = (
                            target_xy is not None
                            and math.hypot(*target_xy) > 0.45
                            and math.hypot(xb - target_xy[0], yb - target_xy[1]) <= self.target_mask_radius
                        )
                        if not is_target and clear_x < min_front_x:
                            min_front_x = clear_x
                    elif xb < self.rear_bumper_x:
                        rear_clear = self.rear_bumper_x - xb
                        if rear_clear < min_rear_x:
                            min_rear_x = rear_clear
            angle += scan.angle_increment

        return min_front_x, min_rear_x

    def pub_vel(self, tv: float, tw: float):
        if (tv <= 0.0 and self.prev_v > 0.0) or (tv >= 0.0 and self.prev_v < 0.0):
            step = 2.5 * self.acc_lin * self.dt
            self.prev_v += max(-step, min(step, tv - self.prev_v))
        else:
            self.prev_v += max(-self.acc_lin * self.dt, min(self.acc_lin * self.dt, tv - self.prev_v))
        self.prev_w += max(-self.acc_ang * self.dt, min(self.acc_ang * self.dt, tw - self.prev_w))

        cmd = Twist()
        cmd.linear.x = float(self.prev_v)
        cmd.angular.z = float(self.prev_w)
        self.pub_cmd.publish(cmd)

    def loop(self):
        now = self.get_clock().now()
        if self.last_rx is None:
            self.pub_vel(0.0, 0.0)
            return

        lost_dt = (now - self.last_rx).nanoseconds * 1e-9

        # 1. Target hilang (> 1.8s): berhenti penuh dan hapus masking target
        if lost_dt > self.timeout:
            self.dist_hist.clear()
            self.yaw_hist.clear()
            self.last_target_xy = None
            self.last_tv = 0.0
            self.last_tw = 0.0
            self.pub_vel(0.0, 0.0)
            self.get_logger().info(
                f'[BASE+LIDAR:LOST] lost={lost_dt:.1f}s | v=0.00 | w=0.00',
                throttle_duration_sec=1.0
            )
            return

        # 2. Jeda antar-frame CPU (0.75s - 1.80s): pertahankan masking target terakhir
        if lost_dt > self.hold_timeout:
            decay = max(0.0, 1.0 - (lost_dt - self.hold_timeout) / max(self.timeout - self.hold_timeout, 0.1))
            min_front_x, min_rear_x = self.get_corridor_clearance(self.last_target_xy)
            tv = self.last_tv * decay
            tw = self.last_tw * decay
            if tv > 0.0 and min_front_x <= self.bumper_stop_dist:
                tv = 0.0
            if tv < 0.0 and min_rear_x <= self.rear_stop_dist:
                tv = 0.0
            self.pub_vel(tv, tw)
            self.get_logger().info(
                f'[BASE+LIDAR:COAST] dt={lost_dt:.2f}s | clr_x={min_front_x:.2f}m | v={self.prev_v:.2f} | w={self.prev_w:.2f}',
                throttle_duration_sec=0.5
            )
            return

        # 3. Deteksi aktif
        xy = self.to_robot(self.latest_msg)
        if xy is None:
            self.pub_vel(0.0, 0.0)
            return

        self.last_target_xy = xy
        raw_yaw = math.atan2(xy[1], xy[0])
        self.dist_hist.append(math.hypot(xy[0], xy[1]))
        self.yaw_hist.append(raw_yaw)

        dist = sorted(self.dist_hist)[len(self.dist_hist) // 2]
        yaw_err = sorted(self.yaw_hist)[len(self.yaw_hist) // 2]

        tw = 0.0 if abs(yaw_err) <= self.yaw_db else max(-self.max_ang, min(self.max_ang, self.kp_ang * yaw_err))

        d_err = dist - self.d_standoff
        if abs(d_err) <= self.dist_db:
            tv = 0.0
        elif d_err > 0.0:
            align_factor = max(0.2, math.cos(min(abs(yaw_err), math.pi / 2.0)))
            tv = min(self.max_lin, self.kp_lin * d_err * align_factor)
        else:
            tv = max(self.max_rev, self.kp_lin * d_err)

        min_front_x, min_rear_x = self.get_corridor_clearance(xy)
        state = 'CLEAR'

        if tv < 0.0 and min_rear_x <= self.rear_stop_dist:
            tv = 0.0
            state = 'REAR_STOP'
        elif tv > 0.0:
            if min_front_x <= self.bumper_stop_dist:
                tv = 0.0
                state = 'FRONT_STOP'
            elif min_front_x < self.bumper_slow_dist:
                ratio = (min_front_x - self.bumper_stop_dist) / max(self.bumper_slow_dist - self.bumper_stop_dist, 0.05)
                tv *= max(0.0, min(1.0, ratio))
                state = 'SLOW'

        self.last_tv = tv
        self.last_tw = tw
        self.pub_vel(tv, tw)
        self.get_logger().info(
            f'[BASE+LIDAR:{state}] dist={dist:.2f}m | clr_x={min_front_x:.2f}m | v={self.prev_v:.2f} | w={self.prev_w:.2f}',
            throttle_duration_sec=0.5
        )


def main(args=None):
    rclpy.init(args=args)
    node = BaselineLidarFollower()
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

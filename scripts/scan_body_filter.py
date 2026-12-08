#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
import tf2_ros


class ScanBodyFilter(Node):
    def __init__(self):
        super().__init__('scan_body_filter')
        # Dimensi sasis di base_footprint (57 cm x 50 cm + margin tiang penyangga)
        self.robot_frame = self.declare_parameter('robot_frame', 'base_footprint').value
        self.half_x = float(self.declare_parameter('half_x', 0.30).value)
        self.half_y = float(self.declare_parameter('half_y', 0.265).value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.cached_tf = None

        self.sub = self.create_subscription(
            LaserScan, '/scan_raw', self.scan_cb, qos_profile_sensor_data
        )
        self.pub = self.create_publisher(
            LaserScan, '/scan', qos_profile_sensor_data
        )
        self.get_logger().info(
            f'ScanBodyFilter aktif: menyaring bodi +/-{self.half_x}m x +/-{self.half_y}m pada frame {self.robot_frame}'
        )

    def get_laser_to_base(self, laser_frame: str):
        if self.cached_tf is not None:
            return self.cached_tf
        try:
            tf = self.tf_buffer.lookup_transform(
                self.robot_frame, laser_frame, rclpy.time.Time(), timeout=Duration(seconds=0.05)
            )
            tx = tf.transform.translation.x
            ty = tf.transform.translation.y
            q = tf.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.cached_tf = (tx, ty, math.cos(yaw), math.sin(yaw))
            return self.cached_tf
        except Exception:
            # Fallback sesuai URDF RAMABOT V3 (x=+0.275m, yaw=pi)
            return (0.275, 0.0, -1.0, 0.0)

    def scan_cb(self, msg: LaserScan):
        tx, ty, cos_l, sin_l = self.get_laser_to_base(msg.header.frame_id)
        filtered = list(msg.ranges)
        angle = msg.angle_min

        for i, r in enumerate(filtered):
            if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                xl = r * math.cos(angle)
                yl = r * math.sin(angle)
                xb = tx + xl * cos_l - yl * sin_l
                yb = ty + xl * sin_l + yl * cos_l
                if abs(xb) <= self.half_x and abs(yb) <= self.half_y:
                    filtered[i] = float('inf')
            angle += msg.angle_increment

        msg.ranges = filtered
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ScanBodyFilter()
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

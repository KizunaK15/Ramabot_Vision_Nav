#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from cv_bridge import CvBridge
import cv2
import numpy as np
import tf2_ros
import tf2_geometry_msgs


class HumanDetectorNode(Node):
    def __init__(self):
        super().__init__('human_detector_node')

        self.bridge = CvBridge()
        self.latest_depth = None
        self.depth_received_logged = False
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.u_grid = None
        self.v_grid = None
        self.frame_count = 0
        self.last_box = None
        self.last_label = ''

        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.sub_color = self.create_subscription(
            Image, '/camera/color/image_raw', self.color_callback, qos_profile_sensor_data)
        self.sub_depth_sim = self.create_subscription(
            Image, '/camera/realsense_d435/depth/image_raw', self.depth_callback, qos_profile_sensor_data)
        self.sub_depth_hw = self.create_subscription(
            Image, '/camera/depth/image_rect_raw', self.depth_callback, qos_profile_sensor_data)
        self.sub_info = self.create_subscription(
            CameraInfo, '/camera/color/camera_info', self.info_callback, qos_profile_sensor_data)

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_debug = self.create_publisher(Image, '/human_detection/debug_image', 10)
        self.pub_marker = self.create_publisher(Marker, '/human_detection/marker', 10)

        self.get_logger().info('Human Detector Node (Dual-Topic Depth + TF2 3D Filter) siap.')

    def info_callback(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]
            h, w = msg.height, msg.width
            self.u_grid, self.v_grid = np.meshgrid(np.arange(w), np.arange(h))

    def depth_callback(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                depth_mm = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
                self.latest_depth = depth_mm.astype(np.float32) / 1000.0
            else:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')

            if not self.depth_received_logged:
                self.depth_received_logged = True
                self.get_logger().info(
                    f'Stream depth diterima ({self.latest_depth.shape[1]}x{self.latest_depth.shape[0]}, {msg.encoding}).'
                )
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi depth image: {e}')

    def quat_to_rot_matrix(self, q):
        x, y, z, w = q.x, q.y, q.z, q.w
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
            [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)]
        ], dtype=np.float32)

    def detect_human_box(self, frame):
        scale_factor = 1.5
        resized = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
        boxes, _ = self.hog.detectMultiScale(
            resized, winStride=(4, 4), padding=(8, 8), scale=1.03, hitThreshold=-0.2
        )

        best_box = None
        max_area = 0
        for (x, y, w, h) in boxes:
            area = w * h
            if area > max_area:
                max_area = area
                best_box = (
                    int(x / scale_factor),
                    int(y / scale_factor),
                    int(w / scale_factor),
                    int(h / scale_factor),
                )

        if best_box is not None:
            return best_box

        if self.latest_depth is not None and self.u_grid is not None:
            depth = np.nan_to_num(self.latest_depth, nan=0.0, posinf=0.0, neginf=0.0)
            if depth.shape != self.u_grid.shape:
                h, w = depth.shape
                self.u_grid, self.v_grid = np.meshgrid(np.arange(w), np.arange(h))

            x_cam = (self.u_grid - self.cx) * depth / self.fx
            y_cam = (self.v_grid - self.cy) * depth / self.fy
            z_cam = depth

            try:
                tf_base = self.tf_buffer.lookup_transform(
                    'base_footprint', 'camera_depth_optical_frame', rclpy.time.Time()
                )
                R = self.quat_to_rot_matrix(tf_base.transform.rotation)
                tz = tf_base.transform.translation.z
                z_base = R[2, 0] * x_cam + R[2, 1] * y_cam + R[2, 2] * z_cam + tz
            except Exception:
                z_base = 0.20 - y_cam

            valid = (depth > 0.4) & (depth < 4.2) & (z_base > 0.20) & (z_base < 1.95)
            dx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
            dy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
            edges = (dx > 0.15) | (dy > 0.15)

            fg_mask = np.where(valid & (~edges), 255, 0).astype(np.uint8)
            kernel = np.ones((3, 3), np.uint8)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            img_h, img_w = depth.shape
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if 32 <= h <= img_h * 0.95 and 15 <= w <= img_w * 0.45 and h > w * 0.85:
                    area = w * h
                    if area > max_area:
                        max_area = area
                        best_box = (x, y, w, h)

        return best_box

    def publish_3d_marker(self, pose_stamped: PoseStamped):
        marker = Marker()
        marker.header = pose_stamped.header
        marker.ns = 'detected_human'
        marker.id = 0
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose = pose_stamped.pose
        marker.pose.position.z = 0.85
        marker.scale.x = 0.50
        marker.scale.y = 0.50
        marker.scale.z = 1.70
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.2
        marker.color.a = 0.65
        marker.lifetime.sec = 1
        self.pub_marker.publish(marker)

    def color_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi color image: {e}')
            return

        self.frame_count += 1
        if self.frame_count % 2 == 0 and self.latest_depth is not None and self.fx is not None:
            best_box = self.detect_human_box(frame)
            self.last_box = best_box

            if best_box is not None:
                x, y, w, h = best_box
                u = int(x + w / 2)
                v = int(y + h / 2)

                roi_u1 = max(0, u - 5)
                roi_u2 = min(self.latest_depth.shape[1], u + 5)
                roi_v1 = max(0, v - 8)
                roi_v2 = min(self.latest_depth.shape[0], v + 8)
                depth_roi = self.latest_depth[roi_v1:roi_v2, roi_u1:roi_u2]
                valid_depths = depth_roi[np.isfinite(depth_roi) & (depth_roi > 0.3) & (depth_roi < 5.0)]

                if len(valid_depths) > 0:
                    z_cam = float(np.median(valid_depths))
                    x_cam = (u - self.cx) * z_cam / self.fx
                    y_cam = (v - self.cy) * z_cam / self.fy

                    cam_pose = PoseStamped()
                    cam_pose.header.stamp = msg.header.stamp
                    cam_pose.header.frame_id = 'camera_depth_optical_frame'
                    cam_pose.pose.position.x = x_cam
                    cam_pose.pose.position.y = y_cam
                    cam_pose.pose.position.z = z_cam
                    cam_pose.pose.orientation.w = 1.0

                    try:
                        transform = self.tf_buffer.lookup_transform(
                            'base_footprint',
                            'camera_depth_optical_frame',
                            rclpy.time.Time()
                        )
                        robot_pose = tf2_geometry_msgs.do_transform_pose_stamped(cam_pose, transform)
                        robot_pose.pose.orientation.x = 0.0; robot_pose.pose.orientation.y = 0.0; robot_pose.pose.orientation.z = 0.0; robot_pose.pose.orientation.w = 1.0
                        robot_pose.pose.orientation.x = 0.0
                        robot_pose.pose.orientation.y = 0.0
                        robot_pose.pose.orientation.z = 0.0
                        robot_pose.pose.orientation.w = 1.0
                        self.pub_pose.publish(robot_pose)
                        self.publish_3d_marker(robot_pose)
                        self.last_label = f'Human: {z_cam:.2f}m (X:{robot_pose.pose.position.x:.2f}, Y:{robot_pose.pose.position.y:.2f})'
                    except Exception:
                        self.pub_pose.publish(cam_pose)
                        self.publish_3d_marker(cam_pose)
                        self.last_label = f'Human: {z_cam:.2f}m'

        if self.last_box is not None:
            x, y, w, h = self.last_box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, self.last_label, (max(4, x - 20), max(16, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)

        debug_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        debug_msg.header = msg.header
        self.pub_debug.publish(debug_msg)


def main(args=None):
    rclpy.init(args=args)
    node = HumanDetectorNode()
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

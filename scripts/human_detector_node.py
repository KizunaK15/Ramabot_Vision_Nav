#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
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
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.sub_color = self.create_subscription(
            Image, '/camera/color/image_raw', self.color_callback, 10)
        self.sub_depth = self.create_subscription(
            Image, '/camera/depth/image_rect_raw', self.depth_callback, 10)
        self.sub_info = self.create_subscription(
            CameraInfo, '/camera/color/camera_info', self.info_callback, 10)

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_debug = self.create_publisher(Image, '/human_detection/debug_image', 10)

        self.get_logger().info('Human Detector Node (D435 Vision) aktif.')

    def info_callback(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = msg.k[0]
            self.cx = msg.k[2]
            self.fy = msg.k[4]
            self.cy = msg.k[5]

    def depth_callback(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                depth_mm = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
                self.latest_depth = depth_mm.astype(np.float32) / 1000.0
            else:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi depth image: {e}')

    def color_callback(self, msg: Image):
        if self.latest_depth is None or self.fx is None:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi color image: {e}')
            return

        boxes, _ = self.hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05
        )

        best_box = None
        max_area = 0
        for (x, y, w, h) in boxes:
            area = w * h
            if area > max_area:
                max_area = area
                best_box = (x, y, w, h)

        if best_box is not None:
            x, y, w, h = best_box
            u = int(x + w / 2)
            v = int(y + h / 2)

            roi_u1 = max(0, u - 10)
            roi_u2 = min(self.latest_depth.shape[1], u + 10)
            roi_v1 = max(0, v - 15)
            roi_v2 = min(self.latest_depth.shape[0], v + 15)
            depth_roi = self.latest_depth[roi_v1:roi_v2, roi_u1:roi_u2]
            valid_depths = depth_roi[np.isfinite(depth_roi) & (depth_roi > 0.2) & (depth_roi < 6.0)]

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
                    self.pub_pose.publish(robot_pose)
                    label = f'Human: {z_cam:.2f}m (X:{robot_pose.pose.position.x:.2f}, Y:{robot_pose.pose.position.y:.2f})'
                except Exception:
                    self.pub_pose.publish(cam_pose)
                    label = f'Human (cam): {z_cam:.2f}m'

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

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
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()

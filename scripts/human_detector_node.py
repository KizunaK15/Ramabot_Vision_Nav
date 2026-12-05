#!/usr/bin/env python3
import os
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort
import tf2_ros
import tf2_geometry_msgs


class HumanDetectorNode(Node):
    def __init__(self):
        super().__init__('human_detector_node')

        self.conf_thresh = self.declare_parameter('conf_threshold', 0.55).value
        self.nms_thresh = self.declare_parameter('nms_threshold', 0.45).value
        self.min_dist = self.declare_parameter('min_distance', 0.45).value
        self.max_dist = self.declare_parameter('max_distance', 4.00).value
        self.min_height = self.declare_parameter('min_height', 0.25).value
        self.max_height = self.declare_parameter('max_height', 1.85).value
        # Parameter kalibrasi kedalaman empiris D435 (menghilangkan bias kuadratik jarak jauh)
        self.depth_scale = float(self.declare_parameter('depth_scale', 0.895).value)
        self.depth_offset = float(self.declare_parameter('depth_offset', -0.02).value)
        self.input_size = 416

        default_model = os.path.expanduser('~/ramabot_vision_ws/src/rama_navigation/models/yolov8n.onnx')
        if not os.path.exists(default_model):
            pkg_share = get_package_share_directory('rama_navigation')
            default_model = os.path.join(pkg_share, 'models', 'yolov8n.onnx')
        model_path = self.declare_parameter('model_path', default_model).value

        if not os.path.exists(model_path):
            self.get_logger().error(f'Model YOLOv8n tidak ditemukan di: {model_path}')
            raise FileNotFoundError(model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name

        self.bridge = CvBridge()
        self.latest_depth = None
        self.frame_count = 0
        self.depth_received_logged = False
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.sub_color = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.color_callback, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))
        self.sub_depth_aligned = self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))
        self.sub_depth_hw = self.create_subscription(
            Image, '/camera/camera/depth/image_rect_raw', self.depth_callback, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))
        self.sub_info = self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info', self.info_callback, QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_debug = self.create_publisher(Image, '/human_detection/debug_image', 10)
        self.pub_debug_comp = self.create_publisher(CompressedImage, '/human_detection/debug_image/compressed', 1)
        self.pub_marker = self.create_publisher(Marker, '/human_detection/marker', 10)

        self.get_logger().info(
            f'YOLOv8n Detector aktif (scale={self.depth_scale}, offset={self.depth_offset}m, imgsz={self.input_size}).'
        )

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

            if not self.depth_received_logged:
                self.depth_received_logged = True
                self.get_logger().info(
                    f'Stream depth diterima ({self.latest_depth.shape[1]}x{self.latest_depth.shape[0]}, {msg.encoding}).'
                )
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi depth image: {e}')

    def detect_yolov8_person(self, frame):
        img_h, img_w = frame.shape[:2]
        scale = min(self.input_size / img_w, self.input_size / img_h)
        nw, nh = int(img_w * scale), int(img_h * scale)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - nw) // 2
        pad_y = (self.input_size - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0).T
        person_scores = preds[:, 4]
        mask = person_scores >= self.conf_thresh
        preds = preds[mask]
        scores = person_scores[mask]

        if len(preds) == 0:
            return None, 0.0

        boxes = []
        confidences = []
        for row, conf in zip(preds, scores):
            cx, cy, w, h = row[0], row[1], row[2], row[3]
            x1 = int(((cx - w / 2.0) - pad_x) / scale)
            y1 = int(((cy - h / 2.0) - pad_y) / scale)
            bw = int(w / scale)
            bh = int(h / scale)
            x1 = max(0, min(img_w - 1, x1))
            y1 = max(0, min(img_h - 1, y1))
            bw = max(1, min(img_w - x1, bw))
            bh = max(1, min(img_h - y1, bh))
            boxes.append([x1, y1, bw, bh])
            confidences.append(float(conf))

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)
        if len(indices) == 0:
            return None, 0.0

        best_box = None
        best_score = 0.0
        max_metric = 0.0
        for idx in indices.flatten():
            x, y, w, h = boxes[idx]
            conf = confidences[idx]
            metric = (w * h) * conf
            if metric > max_metric:
                max_metric = metric
                best_box = (x, y, w, h)
                best_score = conf

        return best_box, best_score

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
        self.frame_count += 1
        if self.frame_count % 2 != 0:
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi color image: {e}')
            return

        if self.latest_depth is not None and self.fx is not None:
            best_box, conf = self.detect_yolov8_person(frame)

            if best_box is not None:
                x, y, w, h = best_box
                # Skala koordinat jika resolusi depth berbeda dari color
                dh, dw = self.latest_depth.shape[:2]
                fh, fw = frame.shape[:2]
                sx, sy = dw / float(fw), dh / float(fh)

                # Inti torso sempit (38%-62% lebar, 25%-55% tinggi) untuk menolak dinding belakang pada jarak >= 3m
                roi_u1 = max(0, int((x + 0.38 * w) * sx))
                roi_u2 = min(dw, max(roi_u1 + 2, int((x + 0.62 * w) * sx)))
                roi_v1 = max(0, int((y + 0.25 * h) * sy))
                roi_v2 = min(dh, max(roi_v1 + 2, int((y + 0.55 * h) * sy)))

                depth_roi = self.latest_depth[roi_v1:roi_v2, roi_u1:roi_u2]
                valid_depths = depth_roi[np.isfinite(depth_roi) & (depth_roi > self.min_dist) & (depth_roi < self.max_dist)]

                if len(valid_depths) >= 8:
                    # Persentil ke-20 (lower-quartile foreground) + koreksi kalibrasi D435
                    z_raw = float(np.percentile(valid_depths, 20))
                    z_cam = max(self.min_dist, z_raw * self.depth_scale + self.depth_offset)

                    u = int(x + w / 2.0)
                    v = int(y + h / 2.0)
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
                            'base_footprint', 'camera_depth_optical_frame', rclpy.time.Time()
                        )
                        robot_pose = tf2_geometry_msgs.do_transform_pose_stamped(cam_pose, transform)
                        robot_pose.pose.orientation.x = 0.0
                        robot_pose.pose.orientation.y = 0.0
                        robot_pose.pose.orientation.z = 0.0
                        robot_pose.pose.orientation.w = 1.0

                        rx = robot_pose.pose.position.x
                        rz = robot_pose.pose.position.z
                        if self.min_dist <= rx <= self.max_dist and self.min_height <= rz <= self.max_height:
                            self.pub_pose.publish(robot_pose)
                            self.publish_3d_marker(robot_pose)
                            label = f'Person ({conf:.2f}): {rx:.2f}m (Y:{robot_pose.pose.position.y:.2f})'
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                            cv2.rectangle(frame, (int(roi_u1 / sx), int(roi_v1 / sy)),
                                          (int(roi_u2 / sx), int(roi_v2 / sy)), (255, 200, 0), 1)
                            cv2.putText(frame, label, (max(4, x), max(18, y - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
                    except Exception:
                        self.pub_pose.publish(cam_pose)
                        self.publish_3d_marker(cam_pose)

        if self.pub_debug.get_subscription_count() > 0:
            debug_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            debug_msg.header = msg.header
            self.pub_debug.publish(debug_msg)
        if self.pub_debug_comp.get_subscription_count() > 0:
            ok, enc = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                comp_msg = CompressedImage()
                comp_msg.header = msg.header
                comp_msg.format = 'jpeg'
                comp_msg.data = enc.tobytes()
                self.pub_debug_comp.publish(comp_msg)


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

#!/usr/bin/env python3
import os
import time
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image, CameraInfo
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import String
from std_srvs.srv import Trigger
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort
import tf2_ros
import tf2_geometry_msgs


class HumanDetectorNode(Node):
    def __init__(self):
        super().__init__('human_detector_node')

        # Parameter deteksi dasar
        self.conf_thresh = float(self.declare_parameter('conf_threshold', 0.38).value)
        self.nms_thresh = float(self.declare_parameter('nms_threshold', 0.45).value)
        self.min_dist = float(self.declare_parameter('min_distance', 0.35).value)
        self.max_dist = float(self.declare_parameter('max_distance', 4.00).value)
        self.min_height = float(self.declare_parameter('min_height', 0.25).value)
        self.max_height = float(self.declare_parameter('max_height', 1.85).value)
        self.depth_scale = float(self.declare_parameter('depth_scale', 0.895).value)
        self.depth_offset = float(self.declare_parameter('depth_offset', -0.02).value)
        self.input_size = 416

        # Parameter Target Lock & Prioritization
        self.lock_acquire_frames = int(self.declare_parameter('lock_acquire_frames', 3).value)
        self.lock_timeout = float(self.declare_parameter('lock_timeout', 3.5).value)
        self.spatial_gate_base = float(self.declare_parameter('spatial_gate_base', 0.85).value)
        self.spatial_gate_max = float(self.declare_parameter('spatial_gate_max', 1.45).value)
        self.hist_min_sim = float(self.declare_parameter('hist_min_similarity', 0.42).value)
        self.engage_max_dist = float(self.declare_parameter('engage_max_dist', 2.80).value)
        self.engage_max_lat = float(self.declare_parameter('engage_max_lat', 0.70).value)

        default_model = os.path.expanduser('~/ramabot_vision_ws/src/rama_navigation/models/yolov8n.onnx')
        if not os.path.exists(default_model):
            pkg_share = get_package_share_directory('rama_navigation')
            default_model = os.path.join(pkg_share, 'models', 'yolov8n.onnx')
        model_path = self.declare_parameter('model_path', default_model).value

        if not os.path.exists(model_path):
            self.get_logger().error(f'Model YOLOv8n tidak ditemukan di: {model_path}')
            raise FileNotFoundError(model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail_providers = ort.get_available_providers()
        use_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in avail_providers else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=use_providers)
        self.input_name = self.session.get_inputs()[0].name

        self.bridge = CvBridge()
        self.latest_depth = None
        self.depth_received_logged = False
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        # State mesin pengunci target
        self.lock_state = 'UNLOCKED'  # UNLOCKED | ACQUIRING | LOCKED
        self.target_id = 0
        self.acquire_count = 0
        self.locked_world_xy = None   # Posisi pada frame odom (atau base_footprint)
        self.locked_vel_xy = (0.0, 0.0)
        self.locked_hist = None
        self.last_lock_seen_t = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.sub_color = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.color_callback, qos_sensor)
        self.sub_depth_aligned = self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, qos_sensor)
        self.sub_depth_hw = self.create_subscription(
            Image, '/camera/camera/depth/image_rect_raw', self.depth_callback, qos_sensor)
        self.sub_info = self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info', self.info_callback, qos_sensor)

        self.pub_pose = self.create_publisher(PoseStamped, '/human_detection/target_pose', 10)
        self.pub_lock_status = self.create_publisher(String, '/human_detection/lock_status', 10)
        self.pub_debug = self.create_publisher(Image, '/human_detection/debug_image', 10)
        self.pub_debug_comp = self.create_publisher(CompressedImage, '/human_detection/debug_image/compressed', 1)
        self.pub_marker = self.create_publisher(Marker, '/human_detection/marker', 10)

        self.srv_reset = self.create_service(Trigger, '/human_detection/reset_lock', self.reset_lock_cb)

        self.get_logger().info(
            f'YOLOv8n Detector + Multi-Cue Target Lock aktif | threads=4 | imgsz={self.input_size}'
        )

    def reset_lock_cb(self, request, response):
        self._clear_lock('Manual reset via service')
        response.success = True
        response.message = 'Target lock di-reset ke UNLOCKED.'
        return response

    def _clear_lock(self, reason: str):
        if self.lock_state != 'UNLOCKED':
            self.get_logger().info(f'[LOCK] Reset ke UNLOCKED ({reason})')
        self.lock_state = 'UNLOCKED'
        self.acquire_count = 0
        self.locked_world_xy = None
        self.locked_vel_xy = (0.0, 0.0)
        self.locked_hist = None
        self.last_lock_seen_t = None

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

    def detect_all_persons(self, frame):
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
            return []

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
            if bh >= 0.55 * bw:
                boxes.append([x1, y1, bw, bh])
                confidences.append(float(conf))

        if len(boxes) == 0:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)
        if len(indices) == 0:
            return []

        detections = []
        for idx in indices.flatten():
            x, y, w, h = boxes[idx]
            detections.append({'box': (x, y, w, h), 'conf': confidences[idx]})
        return detections

    def compute_torso_hist(self, frame, box):
        x, y, w, h = box
        fh, fw = frame.shape[:2]
        # Ambil area torso tengah untuk menghindari background dan kepala/kaki
        x1 = max(0, int(x + 0.25 * w))
        x2 = min(fw, max(x1 + 2, int(x + 0.75 * w)))
        y1 = max(0, int(y + 0.20 * h))
        y2 = min(fh, max(y1 + 2, int(y + 0.60 * h)))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Saring piksel terlalu gelap/terang ekstrem agar stabil terhadap perubahan pencahayaan
        mask = cv2.inRange(hsv, (0, 25, 30), (180, 255, 245))
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        return hist

    @staticmethod
    def hist_similarity(h1, h2):
        if h1 is None or h2 is None:
            return 0.5
        bhatt = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
        return max(0.0, min(1.0, 1.0 - bhatt))

    @staticmethod
    def box_iou(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter == 0:
            return 0.0
        union = w1 * h1 + w2 * h2 - inter
        return inter / float(max(union, 1))

    def project_candidate(self, frame, msg_stamp, box):
        x, y, w, h = box
        dh, dw = self.latest_depth.shape[:2]
        fh, fw = frame.shape[:2]
        sx, sy = dw / float(fw), dh / float(fh)

        roi_u1 = max(0, int((x + 0.38 * w) * sx))
        roi_u2 = min(dw, max(roi_u1 + 2, int((x + 0.62 * w) * sx)))
        roi_v1 = max(0, int((y + 0.25 * h) * sy))
        roi_v2 = min(dh, max(roi_v1 + 2, int((y + 0.55 * h) * sy)))

        depth_roi = self.latest_depth[roi_v1:roi_v2, roi_u1:roi_u2]
        valid_depths = depth_roi[np.isfinite(depth_roi) & (depth_roi > self.min_dist) & (depth_roi < self.max_dist)]
        if len(valid_depths) < 8:
            return None

        z_raw = float(np.percentile(valid_depths, 20))
        z_cam = max(self.min_dist, z_raw * self.depth_scale + self.depth_offset)

        u = int(x + w / 2.0)
        v = int(y + h / 2.0)
        x_cam = (u - self.cx) * z_cam / self.fx
        y_cam = (v - self.cy) * z_cam / self.fy

        cam_pose = PoseStamped()
        cam_pose.header.stamp = msg_stamp
        cam_pose.header.frame_id = 'camera_depth_optical_frame'
        cam_pose.pose.position.x = x_cam
        cam_pose.pose.position.y = y_cam
        cam_pose.pose.position.z = z_cam
        cam_pose.pose.orientation.w = 1.0

        try:
            tf_base = self.tf_buffer.lookup_transform(
                'base_footprint', 'camera_depth_optical_frame', rclpy.time.Time()
            )
            robot_pose = tf2_geometry_msgs.do_transform_pose_stamped(cam_pose, tf_base)
            robot_pose.pose.orientation.x = 0.0
            robot_pose.pose.orientation.y = 0.0
            robot_pose.pose.orientation.z = 0.0
            robot_pose.pose.orientation.w = 1.0
        except Exception:
            return None

        rx = robot_pose.pose.position.x
        ry = robot_pose.pose.position.y
        rz = robot_pose.pose.position.z
        if not (self.min_dist <= rx <= self.max_dist and self.min_height <= rz <= self.max_height):
            return None

        # Transformasi ke odom agar posisi target tahan terhadap rotasi robot
        world_xy = (rx, ry)
        try:
            tf_odom = self.tf_buffer.lookup_transform(
                'odom', 'base_footprint', rclpy.time.Time()
            )
            odom_pose = tf2_geometry_msgs.do_transform_pose_stamped(robot_pose, tf_odom)
            world_xy = (odom_pose.pose.position.x, odom_pose.pose.position.y)
        except Exception:
            pass

        return {
            'box': box,
            'roi_px': (int(roi_u1 / sx), int(roi_v1 / sy), int(roi_u2 / sx), int(roi_v2 / sy)),
            'robot_pose': robot_pose,
            'rx': rx,
            'ry': ry,
            'world_xy': world_xy,
            'hist': self.compute_torso_hist(frame, box),
        }

    def publish_3d_marker(self, pose_stamped: PoseStamped, locked: bool):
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
        if locked:
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.2
            marker.color.a = 0.75
        else:
            marker.color.r = 1.0
            marker.color.g = 0.75
            marker.color.b = 0.0
            marker.color.a = 0.55
        marker.lifetime.sec = 1
        self.pub_marker.publish(marker)

    def color_callback(self, msg: Image):
        if self.latest_depth is None or self.fx is None:
            return

        t0 = time.perf_counter()
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'Gagal konversi color image: {e}')
            return

        now_sec = time.monotonic()

        # Cek kedaluwarsa lock jika target hilang terlalu lama
        if self.lock_state != 'UNLOCKED' and self.last_lock_seen_t is not None:
            if (now_sec - self.last_lock_seen_t) > self.lock_timeout:
                self._clear_lock(f'Target hilang > {self.lock_timeout:.1f}s')

        raw_dets = self.detect_all_persons(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        candidates = []
        for d in raw_dets:
            proj = self.project_candidate(frame, msg.header.stamp, d['box'])
            if proj is not None:
                proj['conf'] = d['conf']
                candidates.append(proj)

        selected = None

        if self.lock_state == 'UNLOCKED':
            # Prioritaskan orang di zona interaksi depan (tengah & dekat)
            best_score = -1.0
            for c in candidates:
                if c['rx'] <= self.engage_max_dist and abs(c['ry']) <= self.engage_max_lat:
                    # Skor prioritas: sentralitas lateral dominan + kedekatan + confidence
                    priority = c['conf'] / ((1.0 + 2.8 * abs(c['ry'])) * (1.0 + 0.25 * c['rx']))
                    if priority > best_score:
                        best_score = priority
                        selected = c

            if selected is not None:
                self.lock_state = 'ACQUIRING'
                self.acquire_count = 1
                self.locked_world_xy = selected['world_xy']
                self.locked_hist = selected['hist']
                self.last_lock_seen_t = now_sec

        else:
            # Mode ACQUIRING atau LOCKED: hanya cocokkan dengan target terkunci
            dt_seen = max(0.05, now_sec - (self.last_lock_seen_t or now_sec))
            pred_x = self.locked_world_xy[0] + self.locked_vel_xy[0] * min(dt_seen, 1.0)
            pred_y = self.locked_world_xy[1] + self.locked_vel_xy[1] * min(dt_seen, 1.0)
            gate_radius = min(self.spatial_gate_max, self.spatial_gate_base + 0.35 * dt_seen)

            best_match_score = -1.0
            for c in candidates:
                d_spatial = math.hypot(c['world_xy'][0] - pred_x, c['world_xy'][1] - pred_y)
                if d_spatial > gate_radius:
                    continue
                sim_hist = self.hist_similarity(self.locked_hist, c['hist'])
                if self.lock_state == 'LOCKED' and sim_hist < self.hist_min_sim and d_spatial > 0.45:
                    continue

                spatial_score = max(0.0, 1.0 - (d_spatial / gate_radius))
                match_score = 0.65 * spatial_score + 0.35 * sim_hist
                if match_score > best_match_score:
                    best_match_score = match_score
                    selected = c

            if selected is not None:
                # Perbarui estimasi kecepatan & posisi target
                if dt_seen < 1.5:
                    vx = (selected['world_xy'][0] - self.locked_world_xy[0]) / dt_seen
                    vy = (selected['world_xy'][1] - self.locked_world_xy[1]) / dt_seen
                    # Batasi kecepatan manusia wajar (<= 1.6 m/s)
                    speed = math.hypot(vx, vy)
                    if speed > 1.6:
                        vx *= 1.6 / speed
                        vy *= 1.6 / speed
                    self.locked_vel_xy = (
                        0.7 * self.locked_vel_xy[0] + 0.3 * vx,
                        0.7 * self.locked_vel_xy[1] + 0.3 * vy,
                    )

                self.locked_world_xy = selected['world_xy']
                self.last_lock_seen_t = now_sec

                # Cek tumpang tindih dengan orang lain sebelum memperbarui histogram warna
                is_occluded = any(
                    (other is not selected) and (self.box_iou(selected['box'], other['box']) > 0.10)
                    for other in candidates
                )
                if not is_occluded and selected['hist'] is not None and self.locked_hist is not None:
                    self.locked_hist = cv2.addWeighted(self.locked_hist, 0.85, selected['hist'], 0.15, 0.0)

                if self.lock_state == 'ACQUIRING':
                    self.acquire_count += 1
                    if self.acquire_count >= self.lock_acquire_frames:
                        self.lock_state = 'LOCKED'
                        self.target_id += 1
                        self.get_logger().info(
                            f'[LOCK] Target #{self.target_id} TERKUNCI di dist={selected["rx"]:.2f}m, y={selected["ry"]:.2f}m'
                        )

        # Publikasikan status lock
        status_msg = String()
        status_msg.data = f'{self.lock_state}:ID={self.target_id}:cand={len(candidates)}'
        self.pub_lock_status.publish(status_msg)

        # Publikasikan pose target hanya jika cocok dengan target aktif
        if selected is not None:
            self.pub_pose.publish(selected['robot_pose'])
            self.publish_3d_marker(selected['robot_pose'], locked=(self.lock_state == 'LOCKED'))
            self.get_logger().info(
                f'[{self.lock_state} #{self.target_id}] dist={selected["rx"]:.2f}m | y={selected["ry"]:.2f}m | '
                f'people={len(candidates)} | conf={selected["conf"]:.2f} | infer={infer_ms:.1f}ms',
                throttle_duration_sec=1.0
            )

        # Render visualisasi debug (Target terkunci = Hijau tebal, Orang lain = Abu-abu/Kuning tipis)
        if self.pub_debug.get_subscription_count() > 0 or self.pub_debug_comp.get_subscription_count() > 0:
            for c in candidates:
                x, y, w, h = c['box']
                if c is selected:
                    color = (0, 255, 0) if self.lock_state == 'LOCKED' else (0, 215, 255)
                    tag = f'LOCKED #{self.target_id}' if self.lock_state == 'LOCKED' else f'LOCKING ({self.acquire_count}/{self.lock_acquire_frames})'
                    label = f'{tag} | {c["rx"]:.2f}m ({infer_ms:.0f}ms)'
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                    ru1, rv1, ru2, rv2 = c['roi_px']
                    cv2.rectangle(frame, (ru1, rv1), (ru2, rv2), (255, 200, 0), 1)
                    cv2.putText(frame, label, (max(4, x), max(20, y - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (160, 160, 160), 1)
                    cv2.putText(frame, f'IGNORED ({c["rx"]:.2f}m)', (max(4, x), max(16, y - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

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

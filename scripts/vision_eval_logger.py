#!/usr/bin/env python3
import csv
import math
import os
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from gazebo_msgs.msg import ModelStates
from sensor_msgs.msg import Image
from tf2_ros import Buffer, TransformListener


class VisionEvalLogger(Node):
    def __init__(self):
        super().__init__('vision_eval_logger')
        self.declare_parameter('scenario_name', 'S_OCCLUSION_D435')
        self.declare_parameter('target_model', 'patient_human')
        self.declare_parameter('output_dir', os.path.expanduser('~/ramabot_vision_logs'))

        self.scenario = self.get_parameter('scenario_name').value
        self.target_model = self.get_parameter('target_model').value
        out_dir = self.get_parameter('output_dir').value
        os.makedirs(out_dir, exist_ok=True)

        ts = time.strftime('%Y%m%d_%H%M%S')
        self.csv_path = os.path.join(out_dir, f'{self.scenario}_{ts}.csv')
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            'timestamp_s', 'scenario', 'latency_ms',
            'robot_x', 'robot_y', 'robot_yaw_rad',
            'det_local_x', 'det_local_y', 'det_local_z',
            'det_map_x', 'det_map_y',
            'gt_map_x', 'gt_map_y',
            'loc_error_m', 'standoff_dist_m'
        ])
        self.csv_file.flush()
        os.fsync(self.csv_file.fileno())

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.last_img_wall_t = None
        self.gt_pose = None
        self.sample_count = 0

        self.create_subscription(Image, '/camera/color/image_raw', self.img_cb, 10)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.gt_cb, 10)
        self.create_subscription(PoseStamped, '/human_detection/target_pose', self.det_cb, 10)

        self.get_logger().info(f'Vision Eval Logger aktif -> {self.csv_path}')

    def img_cb(self, _msg):
        self.last_img_wall_t = time.perf_counter()

    def gt_cb(self, msg):
        if self.target_model in msg.name:
            idx = msg.name.index(self.target_model)
            p = msg.pose[idx].position
            self.gt_pose = (p.x, p.y)

    def det_cb(self, msg):
        now_wall = time.perf_counter()
        latency_ms = (now_wall - self.last_img_wall_t) * 1000.0 if self.last_img_wall_t else -1.0

        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except Exception:
            return

        rx = tf.transform.translation.x
        ry = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        lx = msg.pose.position.x
        ly = msg.pose.position.y
        lz = msg.pose.position.z

        mx = math.cos(yaw) * lx - math.sin(yaw) * ly + rx
        my = math.sin(yaw) * lx + math.cos(yaw) * ly + ry

        gx, gy = self.gt_pose if self.gt_pose is not None else (float('nan'), float('nan'))
        err = math.hypot(mx - gx, my - gy) if self.gt_pose is not None else float('nan')
        standoff = math.hypot(mx - rx, my - ry)

        self.writer.writerow([
            round(time.time(), 3), self.scenario, round(latency_ms, 2),
            round(rx, 4), round(ry, 4), round(yaw, 4),
            round(lx, 4), round(ly, 4), round(lz, 4),
            round(mx, 4), round(my, 4),
            round(gx, 4), round(gy, 4),
            round(err, 4), round(standoff, 4)
        ])
        self.csv_file.flush()
        os.fsync(self.csv_file.fileno())
        self.sample_count += 1

    def destroy_node(self):
        self.csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisionEvalLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

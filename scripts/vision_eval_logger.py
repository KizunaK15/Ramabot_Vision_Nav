#!/usr/bin/env python3
import csv
import math
import os
from datetime import datetime
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

try:
    from gazebo_msgs.msg import ModelStates
    HAS_GAZEBO = True
except ImportError:
    HAS_GAZEBO = False


class VisionEvalLogger(Node):
    def __init__(self):
        super().__init__('vision_eval_logger')

        self.scenario = str(self.declare_parameter('scenario', 'V1_baseline').value)
        self.gt_x = float(self.declare_parameter('gt_x', 0.0).value)
        self.gt_y = float(self.declare_parameter('gt_y', 0.0).value)
        out_dir = str(self.declare_parameter('output_dir', os.path.expanduser('~/ramabot_vision_ws')).value)

        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path = os.path.join(out_dir, f'vision_eval_{self.scenario}_{ts}.csv')

        self.csv_file = open(self.csv_path, 'w', newline='')
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            'timestamp_sec', 'dt_sec', 'inst_hz', 'scenario', 'frame_id',
            'est_x', 'est_y', 'est_z', 'est_dist_m',
            'gt_x', 'gt_y', 'gt_dist_m', 'error_m', 'abs_error_m', 'pct_error'
        ])
        self.csv_file.flush()

        self.start_time = self.get_clock().now().nanoseconds / 1e9
        self.last_msg_time = None
        self.records = []

        self.sub_pose = self.create_subscription(
            PoseStamped, '/human_detection/target_pose', self.pose_cb, 20
        )

        self.get_logger().info(
            f'Logger aktif | Skenario: {self.scenario} | GT: ({self.gt_x:.2f}m, {self.gt_y:.2f}m)'
        )
        self.get_logger().info(f'Menyimpan CSV ke: {self.csv_path} (Tekan Ctrl+C untuk selesai & lihat statistik)')

    def pose_cb(self, msg: PoseStamped):
        now_sec = self.get_clock().now().nanoseconds / 1e9
        dt = (now_sec - self.last_msg_time) if self.last_msg_time is not None else 0.0
        inst_hz = (1.0 / dt) if dt > 1e-4 else 0.0
        self.last_msg_time = now_sec

        ex = float(msg.pose.position.x)
        ey = float(msg.pose.position.y)
        ez = float(msg.pose.position.z)
        est_dist = math.hypot(ex, ey)
        gt_dist = math.hypot(self.gt_x, self.gt_y)

        if gt_dist > 0.0:
            err = est_dist - gt_dist
            abs_err = abs(err)
            pct_err = (abs_err / gt_dist) * 100.0
        else:
            err = 0.0
            abs_err = 0.0
            pct_err = 0.0

        self.records.append((dt, est_dist, err, abs_err, pct_err))
        self.writer.writerow([
            f'{now_sec:.4f}', f'{dt:.4f}', f'{inst_hz:.2f}', self.scenario, msg.header.frame_id,
            f'{ex:.4f}', f'{ey:.4f}', f'{ez:.4f}', f'{est_dist:.4f}',
            f'{self.gt_x:.4f}', f'{self.gt_y:.4f}', f'{gt_dist:.4f}',
            f'{err:.4f}', f'{abs_err:.4f}', f'{pct_err:.2f}'
        ])
        self.csv_file.flush()
        os.fsync(self.csv_file.fileno())

        if len(self.records) % 15 == 0:
            self.get_logger().info(
                f'[{self.scenario}] N={len(self.records)} | Est={est_dist:.2f}m (X:{ex:.2f}, Y:{ey:.2f}) | Rate={inst_hz:.1f}Hz'
            )

    def print_summary(self):
        end_time = self.get_clock().now().nanoseconds / 1e9
        duration = max(1e-3, end_time - self.start_time)
        n = len(self.records)

        print('\n' + '=' * 62)
        print(f'RINGKASAN EVALUASI VISION — SKENARIO: {self.scenario}')
        print(f'Durasi Rekaman : {duration:.2f} detik | Total Deteksi (N): {n}')
        if n > 0:
            eff_hz = n / duration
            dists = [r[1] for r in self.records]
            mean_d = sum(dists) / n
            sd_d = math.sqrt(sum((d - mean_d) ** 2 for d in dists) / max(1, n - 1)) if n > 1 else 0.0
            print(f'Laju Efektif   : {eff_hz:.2f} Hz')
            print(f'Jarak Terukur  : {mean_d:.3f} ± {sd_d:.3f} m')

            gt_dist = math.hypot(self.gt_x, self.gt_y)
            if gt_dist > 0.0:
                mae = sum(r[3] for r in self.records) / n
                rmse = math.sqrt(sum(r[2] ** 2 for r in self.records) / n)
                max_err = max(r[3] for r in self.records)
                mean_pct = sum(r[4] for r in self.records) / n
                print(f'Ground Truth   : {gt_dist:.3f} m')
                print(f'MAE / RMSE     : {mae:.4f} m / {rmse:.4f} m (Max: {max_err:.4f} m | {mean_pct:.2f}%)')
        else:
            print('Tidak ada deteksi manusia (0 False Positive jika skenario kosong).')
        print(f'File CSV       : {self.csv_path}')
        print('=' * 62 + '\n')


def main(args=None):
    rclpy.init(args=args)
    node = VisionEvalLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.print_summary()
        node.csv_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

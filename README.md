<a id="top"></a>

<div align="center">

# 👁️ RAMABOT V3 — Sistem Persepsi Vision RGB-D (Intel RealSense D435) & Person-Following Nav2

**Deteksi manusia *real-time* berbasis RGB-D (Intel RealSense D435) dengan toleransi okulasi parsial tubuh atas, serta navigasi otonom *person-following* berbasis ROS 2 Humble, SLAM Toolbox, dan Navigation2 (Nav2) untuk RAMABOT V3.**

![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20Hawksbill-22314E?logo=ros&logoColor=white)
![Nav2](https://img.shields.io/badge/Navigation2-Nav2-0A66C2)
![Sensor](https://img.shields.io/badge/RGB--D-Intel%20RealSense%20D435-0071C5?logo=intel&logoColor=white)
![LiDAR](https://img.shields.io/badge/LiDAR-RPLIDAR%20A2M8-555555)
![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04%20LTS-E95420?logo=ubuntu&logoColor=white)
![Jetson](https://img.shields.io/badge/NVIDIA-Jetson%20Xavier%20NX-76B900?logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)

[Arsitektur](#arsitektur) · [Rekayasa](#rekayasa) · [Hasil Uji](#hasil) · [Struktur](#struktur) · [Quick Start](#quickstart) · [Logging Evaluasi](#logging) · [Troubleshooting](#troubleshooting)

</div>

---

## 📑 Daftar Isi

1. [Arsitektur Persepsi & Navigasi](#arsitektur)
2. [Solusi Rekayasa & Kalibrasi Parameter](#rekayasa)
3. [Hasil Pengujian Kuantitatif & Validasi Okulasi](#hasil)
4. [Struktur Direktori Paket](#struktur)
5. [Quick Start: Kompilasi & Pengoperasian](#quickstart)
6. [Logging Metrik Evaluasi Penelitian](#logging)
7. [Troubleshooting](#troubleshooting)

---

## 🎯 Latar Belakang

Repositori ini berisi pengembangan subsistem *computer vision* dan *human-following navigation* untuk **RAMABOT V3 (Robot Asisten Medis Autonomous)** pada ekosistem **ROS 2 Humble**. Modul ini mengintegrasikan kamera kedalaman **Intel RealSense D435** dengan sensor **RPLIDAR A2M8** untuk mendeteksi pasien pada alur penerimaan awal (*initial patient reception*), mempertahankan pelacakan meskipun tubuh bagian bawah terhalang rintangan (*partial upper-body occlusion*), dan menavigasikan robot menuju posisi aman (*standoff distance*) menggunakan **SLAM Toolbox** dan **Nav2**.

---

<a id="arsitektur"></a>
## 1. Arsitektur Persepsi & Navigasi

Sistem memadukan data citra warna dan kedalaman terkalibrasi (*dual-topic RGB-D*) dengan pemindaian laser $360^\circ$ untuk memetakan ruang, memfilter rintangan 3D, dan merencanakan lintasan dinamis.

| Subsistem | Spesifikasi & Topik ROS 2 | Peran Sistem |
| :--- | :--- | :--- |
| **Kamera RGB-D** | Intel RealSense D435 (`424×240` `32FC1` depth; `/camera/color/image_raw`, `/camera/realsense_d435/depth/image_rect_raw`, `/camera/depth/color/points`) | Deteksi spasial manusia 3D, estimasi kedalaman target, dan deteksi rintangan 3D pada *local costmap* (`voxel_layer`) |
| **Detektor Manusia 3D** | `human_detector_node.py` $\rightarrow$ `/human_detection/target_pose` (`base_footprint`) & `/human_detection/debug_image` | Segmentasi target manusia dengan toleransi okulasi parsial tubuh atas dan proyeksi koordinat 3D melalui TF2 |
| **Pengikut Target Nav2** | `human_follower_node.py` $\rightarrow$ `/navigate_to_pose` (*Nav2 Action Client*) | Menghitung titik *standoff* aman (`1.0–1.2 m`) di depan manusia dan menerapkan *goal hysteresis* anti-*jitter* |
| **SLAM & Lokalisasi** | `async_slam_toolbox_node` (`mapper_params_online_async.yaml`, `min_laser_range: 0.30 m`) | Pemetaan ruang *real-time* `/map` dan publikasi transformasi `map -> odom` |
| **Perencanaan & Kendali** | Nav2 (`NavfnPlanner` A*, `DWBLocalPlanner`, `VoxelLayer` + `ObstacleLayer` + `InflationLayer`) | Perencanaan lintasan global memutar rintangan dan penghindaran tabrakan dinamis |
| **Jembatan Odometri** | `mcu_odometry_node.py` & `sim_topic_relay.py` | Fusi odometri penggerak diferensial dan sinkronisasi topik sensor simulasi/perangkat keras |

### 🗺️ Diagram Alur Sistem

```mermaid
flowchart LR
    subgraph SENS["📷 Sensor Persepsi & Odometri"]
        direction TB
        RGBD["Intel RealSense D435<br/>RGB + Depth (424×240) + PointCloud2"]
        LIDAR["RPLIDAR A2M8<br/>/scan (min_range ≥ 0.30 m)"]
        ODOM["Encoder + IMU / DiffDrive<br/>/odom + TF (odom → base_footprint)"]
    end
    subgraph VIS["🧠 Pipeline Deteksi & Person-Following"]
        direction TB
        DET["human_detector_node.py<br/>Filter Aspek Okulasi + TF2 3D"] -->|"/human_detection/target_pose"| FOL["human_follower_node.py<br/>Standoff 1.2 m + Hysteresis 0.60 m"]
        DET -.->|"/human_detection/debug_image"| RVIZ["RViz2 / Foxglove Studio"]
    end
    subgraph NAV["🧭 Stack SLAM & Nav2"]
        direction TB
        SLAM["SLAM Toolbox<br/>/map (map → odom)"]
        COST["Costmap 2D & 3D<br/>Static + Obstacle + Voxel + Inflation"]
        PLAN["NavfnPlanner (A*) + DWB Controller"]
    end
    RGBD --> DET
    RGBD --> COST
    LIDAR --> SLAM
    LIDAR --> COST
    ODOM --> SLAM
    ODOM --> PLAN
    FOL -->|"NavigateToPose Goal"| PLAN
    SLAM --> COST
    COST --> PLAN
    PLAN -->|"/cmd_vel"| ODOM
```

### 🌳 Pohon TF

```mermaid
flowchart LR
    M["map"] -->|"SLAM Toolbox"| O["odom"]
    O -->|"mcu_odometry_node / diff_cont"| B["base_footprint"]
    B --> L["base_link"]
    L --> C["camera_link → camera_depth_optical_frame"]
    L --> S["laser_frame"]
```

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="rekayasa"></a>
## 2. Solusi Rekayasa & Kalibrasi Parameter

Selama pengujian pada lingkungan simulasi $6\times6\text{ m}$ (`mapping_room.world`) dengan rintangan partisi `obstacle_1` ($0{,}8\times0{,}8\times0{,}8\text{ m}$), diterapkan empat perbaikan rekayasa utama:

<details open>
<summary><b>1️⃣ Deteksi Tubuh Atas pada Okulasi Parsial</b></summary>

<br>

* **Masalah:** Pada rasio aspek tubuh penuh (`h > w * 1.3`, tinggi minimal `45 px`), ketika kaki hingga pinggang pasien tertutup rintangan setinggi $0{,}80\text{ m}$ (`obstacle_1`), tinggi kontur terdeteksi menyusut sehingga pelacakan terputus.
* **Solusi:** Menurunkan ambang tinggi kontur minimum menjadi **`32 px`** dan memperlonggar rasio aspek menjadi **`h > w * 0.85`**, sehingga segmen dada dan bahu manusia tetap terdeteksi stabil di atas permukaan rintangan:

```python
32 <= h <= img_h * 0.95 and 15 <= w <= img_w * 0.45 and h > w * 0.85
```

</details>

<details open>
<summary><b>2️⃣ Eliminasi <i>Self-Hit</i> LiDAR pada SLAM Toolbox</b></summary>

<br>

* **Masalah:** Pantulan rangka/tiang kamera robot sendiri pada jarak $0{,}239\text{ m}$ terekam oleh `slam_toolbox` (`min_laser_range` bawaan `0.0 m`) sebagai sel dinding hitam di sekitar titik awal `(0, 0)`, menyebabkan `GridBased: failed to create plan` dan `Collision Ahead` saat manuver pemulihan.
* **Solusi:** Menghubungkan `slam_params_file` pada `vision_nav2_sim_launch.py` ke `config/mapper_params_online_async.yaml` dengan **`min_laser_range: 0.30`** m, selaras dengan `obstacle_min_range: 0.28` m pada *local* dan *global costmap*.

</details>

<details open>
<summary><b>3️⃣ Penyesuaian Radius Inflasi terhadap <i>Footprint</i></b></summary>

<br>

* **Masalah:** Radius inflasi `0.35 m` pada *footprint* fisik $0{,}57\text{ m} \times 0{,}50\text{ m}$ memicu tumpang tindih biaya tinggi pada sudut robot saat rotasi di ruang terbatas.
* **Solusi:** Menyesuaikan **`inflation_radius: 0.28`** m (`cost_scaling_factor: 4.5`) dengan *footprint* `[[0.285, 0.25], [0.285, -0.25], [-0.285, -0.25], [-0.285, 0.25]]`, menjaga jarak aman *inscribed radius* ($0{,}25\text{ m}$) sekaligus memberi ruang bebas bagi manuver DWB.

</details>

<details open>
<summary><b>4️⃣ Stabilisasi <i>Goal</i> & Urutan Aktivasi Pengikut</b></summary>

<br>

* Meningkatkan ambang *hysteresis* pembaruan *goal* pada `human_follower_node.py` menjadi **`0.60 m`** agar fluktuasi mikro *centroid* kedalaman tidak memicu *goal preemption* berulang pada `bt_navigator`.
* Mengatur jeda aktivasi `human_follower_node.py` pada `vision_nav2_sim_launch.py` menjadi **`period=15.0`** detik setelah seluruh server *lifecycle* Nav2 berstatus `active`.

</details>

### 📌 Ringkasan Parameter Kunci

| Parameter | Nilai | Berkas Konfigurasi |
| :--- | :---: | :--- |
| Kriteria kontur okulasi parsial | `32 <= h <= 0.95*H`, `h > w * 0.85` | `scripts/human_detector_node.py` |
| `standoff_distance` | `1.0 – 1.2` m | `scripts/human_follower_node.py` / *launch* |
| Ambang *goal hysteresis* | `0.60` m | `scripts/human_follower_node.py` |
| `min_laser_range` (SLAM) | `0.30` m | `config/mapper_params_online_async.yaml` |
| `obstacle_min_range` (laser, *costmap*) / (D435, *voxel*) | `0.28` m / `0.30` m | `config/nav2_params.yaml` |
| `footprint` | `[[0.285, 0.25], [0.285, -0.25], [-0.285, -0.25], [-0.285, 0.25]]` | `config/nav2_params.yaml` |
| `inflation_radius` / `cost_scaling_factor` | `0.28` m / `4.5` | `config/nav2_params.yaml` |

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="hasil"></a>
## 3. Hasil Pengujian Kuantitatif & Validasi Okulasi

Pengujian dilakukan di dalam ruangan simulasi $6\times6\text{ m}$ (`mapping_room.world`) dengan rintangan `obstacle_1` di `(1.20, 1.00)` setinggi $0{,}80\text{ m}$. Model target `patient_human` dipindahkan ke posisi terokulasi parsial di belakang kotak pada `(2.350, 1.150)`. Seluruh koordinat $x, y$ dinyatakan dalam frame `map`.

| Metrik Evaluasi | Hasil Terukur | Keterangan |
| :--- | :--- | :--- |
| **Navigasi Awal ke Target Manusia** | **Sukses (`Goal succeeded`)** | Robot bergerak dari titik awal menuju posisi *standoff* di depan pasien pada `map(1.396, -0.072)` |
| **Deteksi Lokal Okulasi Parsial (`base_footprint`)** | `(1.211, 0.895, 0.828)` m | Komponen ketinggian $z = 0{,}828\text{ m}$ terdeteksi tepat di atas tinggi rintangan `obstacle_1` ($0{,}80\text{ m}$) |
| **Estimasi Posisi Target pada Frame `map`** | `(2.495, 0.957)` m | Hasil transformasi rigid TF2 `map -> base_footprint` ($\theta = 0{,}116\text{ rad} \approx 6{,}7^\circ$) |
| **Ground Truth Target Gazebo (`patient_human`)** | `(2.350, 1.150)` m | Posisi aktual model manusia di belakang rintangan `obstacle_1` |
| **Galat Lokalisasi Spasial Euclidean** | **`0.241` m** | $\Delta x = +0{,}145\text{ m}$, $\Delta y = -0{,}193\text{ m}$ akibat pergeseran *centroid* tubuh atas saat terokulasi |
| **Jarak *Standoff* Terukur & Stabilitas *Goal*** | **`1.505` m** | Selisih $0{,}305\text{ m}$ terhadap *standoff* target $1{,}2\text{ m}$ berada di bawah ambang *hysteresis* $0{,}60\text{ m}$, sehingga *goal* tidak diperbarui dan robot tidak berosilasi |

> [!NOTE]
> Tabel di atas memuat satu nilai terukur per metrik. Untuk analisis statistik (rerata dan simpangan baku), ulangi skenario beberapa kali dan rekam dengan [`vision_eval_logger.py`](#logging).

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="struktur"></a>
## 4. Struktur Direktori Paket

```text
ramabot_vision/                           # folder repositori; nama paket ROS 2: rama_navigation
├── config/
│   ├── gaz_ros2_ctl_use_sim.yaml         # Parameter use_sim_time untuk gazebo_ros2_control
│   ├── mapper_params_online_async.yaml   # Konfigurasi SLAM Toolbox (min_laser_range: 0.30 m)
│   ├── my_controllers.yaml               # Konfigurasi diff_drive_controller & joint_broad
│   ├── nav2_params.yaml                  # Parameter Nav2 (DWB, NavfnPlanner, VoxelLayer, Inflation)
│   └── vision_nav2_sim.rviz              # Konfigurasi RViz2 (Map, Path, D435 PointCloud, Debug Image)
├── launch/
│   ├── vision_nav2_sim_launch.py         # Master launch: Gazebo + D435 + SLAM + Nav2 + Follower
│   ├── nav2_launch.py                    # Peluncuran terpisah stack Nav2
│   ├── slam_launch.py                    # Peluncuran terpisah SLAM Toolbox
│   └── sim_launch.py                     # Simulasi dasar Gazebo
├── meshes/                               # Mesh visual STL
├── scripts/
│   ├── human_detector_node.py            # Deteksi manusia RGB-D + filter okulasi parsial + proyeksi TF2
│   ├── human_follower_node.py            # Perhitungan standoff goal & Nav2 NavigateToPose client
│   ├── mcu_odometry_node.py              # Jembatan odometri & keselamatan Nav2
│   ├── sim_topic_relay.py                # Relay & sinkronisasi topik sensor simulasi
│   └── vision_eval_logger.py             # Perekam metrik evaluasi CSV (latensi, galat 3D, standoff)
├── urdf/                                 # Deskripsi robot Xacro RAMABOT V3 + sensor D435 & RPLIDAR
│   ├── robot.urdf.xacro
│   ├── robot_core.xacro  lidar.xacro  face.xacro
│   └── gazebo_control.xacro  ros2_control.xacro  inertial_macros.xacro
├── worlds/
│   └── mapping_room.world                # Dunia simulasi 6×6 m dengan rintangan uji okulasi obstacle_1
├── CMakeLists.txt
└── package.xml
```

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="quickstart"></a>
## 5. Quick Start: Kompilasi & Pengoperasian

### ✅ Prasyarat

- [ ] Ubuntu 22.04 LTS dengan **ROS 2 Humble Hawksbill** terpasang
- [ ] Paket `navigation2`, `nav2-bringup`, `slam-toolbox`, `gazebo-ros-pkgs`, `ros2-control`, `ros2-controllers`, dan `cv-bridge` terpasang
- [ ] Pada **WSL2**, jalankan RViz2 dengan `LIBGL_ALWAYS_SOFTWARE=1` untuk menghindari konflik *shader* OpenGL Mesa

### 📥 Unduh & Build

```bash
mkdir -p ~/ramabot_vision_ws/src && cd ~/ramabot_vision_ws/src
git clone https://github.com/KizunaK15/Ramabot_V3_Implementation_Vision.git ramabot_vision

cd ~/ramabot_vision_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

> [!TIP]
> Folder repositori bernama `ramabot_vision`, sedangkan nama paket ROS 2 adalah `rama_navigation` (sesuai `package.xml`). Gunakan nama paket pada perintah `ros2 launch` dan `ros2 run`.

### 🚀 Eksekusi Simulasi & Uji Okulasi Parsial

<details open>
<summary><b>1️⃣ Terminal 1 — Gazebo, Detektor D435, SLAM Toolbox, dan Nav2</b></summary>

<br>

```bash
source ~/ramabot_vision_ws/install/setup.bash
ros2 launch rama_navigation vision_nav2_sim_launch.py gui:=false
```

</details>

<details open>
<summary><b>2️⃣ Terminal 2 — Visualisasi RViz2</b></summary>

<br>

```bash
source ~/ramabot_vision_ws/install/setup.bash
LIBGL_ALWAYS_SOFTWARE=1 rviz2 -d ~/ramabot_vision_ws/src/ramabot_vision/config/vision_nav2_sim.rviz
```

</details>

<details open>
<summary><b>3️⃣ Terminal 3 — Skenario Okulasi Parsial di Balik <code>obstacle_1</code></b></summary>

<br>

```bash
source ~/ramabot_vision_ws/install/setup.bash

# Pindahkan target manusia ke belakang obstacle_1 (x=1.2, y=1.0, tinggi=0.8 m)
ros2 service call /gazebo/set_entity_state gazebo_msgs/srv/SetEntityState \
  "{state: {name: 'patient_human', pose: {position: {x: 2.35, y: 1.15, z: 0.0}, orientation: {z: 1.0, w: 0.0}}}}"

# Verifikasi publikasi pose target 3D
ros2 topic echo /human_detection/target_pose --once
```

</details>

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="logging"></a>
## 6. Logging Metrik Evaluasi Penelitian

Node `vision_eval_logger.py` merekam metrik kuantitatif ke berkas CSV pada `~/ramabot_vision_logs/`. Setiap sampel deteksi langsung di-*flush* ke disk (`os.fsync()`) sehingga data tidak hilang saat proses dihentikan paksa.

```bash
source ~/ramabot_vision_ws/install/setup.bash
ros2 run rama_navigation vision_eval_logger.py --ros-args -p scenario_name:=S_OCCLUSION_D435
```

Berkas keluaran bernama `<scenario_name>_YYYYMMDD_HHMMSS.csv`.

| Parameter | Bawaan | Fungsi |
| :--- | :--- | :--- |
| `scenario_name` | `S_OCCLUSION_D435` | Label skenario pada nama berkas dan kolom `scenario` |
| `target_model` | `patient_human` | Nama model Gazebo yang dipakai sebagai *ground truth* |
| `output_dir` | `~/ramabot_vision_logs` | Direktori keluaran CSV |

<details>
<summary><b>📋 Kolom CSV</b></summary>

<br>

| Kolom | Satuan | Deskripsi |
| :--- | :---: | :--- |
| `timestamp_s` | s | Waktu dinding (*epoch*) saat sampel direkam |
| `scenario` | - | Nilai parameter `scenario_name` |
| `latency_ms` | ms | Estimasi latensi: selang waktu dari citra warna terakhir yang diterima hingga `target_pose` diterima (`-1` jika belum ada citra) |
| `robot_x`, `robot_y`, `robot_yaw_rad` | m, rad | Pose `base_footprint` pada frame `map` (TF2) |
| `det_local_x`, `det_local_y`, `det_local_z` | m | Posisi target pada frame `base_footprint` |
| `det_map_x`, `det_map_y` | m | Posisi target pada frame `map` |
| `gt_map_x`, `gt_map_y` | m | Posisi model `patient_human` dari `/gazebo/model_states` (`nan` jika belum diterima) |
| `loc_error_m` | m | Galat Euclidean `det_map` terhadap `gt_map` |
| `standoff_dist_m` | m | Jarak robot ke target pada bidang `map` |

</details>

Ringkasan cepat (rerata galat lokalisasi dan latensi seluruh sampel valid):

```bash
awk -F, 'FNR>1 && $14!="nan" && $3>=0 {e+=$14; l+=$3; n++}
         END {if (n) printf "sampel=%d  galat rerata=%.3f m  latensi rerata=%.1f ms\n", n, e/n, l/n}' \
    ~/ramabot_vision_logs/S_OCCLUSION_D435_*.csv
```

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<a id="troubleshooting"></a>
## 7. Troubleshooting

<details>
<summary><b>🖥️ RViz2 gagal memuat peta atau <i>shader</i> pada WSL2</b></summary>

<br>

Jalankan RViz2 dengan *software rendering* Mesa:

```bash
LIBGL_ALWAYS_SOFTWARE=1 rviz2 -d ~/ramabot_vision_ws/src/ramabot_vision/config/vision_nav2_sim.rviz
```

</details>

<details>
<summary><b>⬛ Dinding hitam muncul di sekitar titik awal pada <code>/map</code></b></summary>

<br>

Pantulan rangka robot pada $0{,}239\text{ m}$ tercatat sebagai dinding. Pastikan SLAM Toolbox memuat `min_laser_range: 0.30`:

```bash
grep -n "min_laser_range" ~/ramabot_vision_ws/src/ramabot_vision/config/mapper_params_online_async.yaml
```

</details>

<details>
<summary><b>👤 Target manusia tidak terdeteksi (<code>/human_detection/target_pose</code> kosong)</b></summary>

<br>

```bash
ros2 topic list | grep -E "human_detection|depth|color"
ros2 topic hz /camera/realsense_d435/depth/image_rect_raw
```

Periksa juga ambang kontur pada `scripts/human_detector_node.py` (`h >= 32` piksel dan `h > w * 0.85`).

</details>

<details>
<summary><b>🧭 <i>Goal</i> tidak terkirim atau <code>GridBased: failed to create plan</code></b></summary>

<br>

`human_follower_node.py` baru aktif 15 detik setelah server Nav2 siap. Periksa status *lifecycle*:

```bash
ros2 lifecycle get /bt_navigator
ros2 lifecycle get /controller_server
ros2 lifecycle get /planner_server
```

</details>

<details>
<summary><b>📄 CSV hanya berisi baris header</b></summary>

<br>

Logger hanya menulis baris ketika tiga syarat terpenuhi. Periksa masing-masing:

```bash
ros2 topic echo /human_detection/target_pose --once        # deteksi aktif
ros2 run tf2_ros tf2_echo map base_footprint               # TF map -> base_footprint tersedia
ros2 topic echo /gazebo/model_states --once | head -n 20   # ground truth Gazebo tersedia
```

</details>

<div align="right"><a href="#top">⬆ kembali ke atas</a></div>

---

<div align="center">

**RAMABOT V3 — Robot Asisten Medis Autonomous** · ROS 2 Humble · Intel RealSense D435 · Navigation2 · Politeknik Negeri Semarang

</div>

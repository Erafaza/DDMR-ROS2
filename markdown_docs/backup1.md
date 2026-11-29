# all\_scripts

> Exported 17 file(s).

## Workspace Structure

<pre>
Misi6/
├── .cache/
│   ├── maze_cache.json  [skipped]
│   └── texture_wall_256.png  [skipped]
├── .vscode/
│   └── settings.json  [skipped]
├── Image/
│   ├── maze_image.webp  [skipped]
│   └── texture_wall.png  [skipped]
├── meshes/
│   ├── bases/
│   │   └── burger_base.stl  [skipped]
│   ├── sensors/
│   │   ├── astra.dae  [skipped]
│   │   ├── astra.jpg  [skipped]
│   │   ├── lds.stl  [skipped]
│   │   ├── r200.dae  [skipped]
│   │   └── r200.jpg  [skipped]
│   └── wheels/
│       ├── left_tire.stl  [skipped]
│       └── right_tire.stl  [skipped]
├── recordings/
│   └── bag_20261129_231046/
│       ├── bag_20261129_231046_0.db3  [skipped]
│       └── metadata.yaml  [skipped]
├── script/
│   ├── Controller/
│   │   ├── <a href="#file-script-controller-init-py">__init__.py</a>  [exported]
│   │   ├── <a href="#file-script-controller-ball-chaser-py">ball_chaser.py</a>  [exported]
│   │   └── <a href="#file-script-controller-control-py">control.py</a>  [exported]
│   ├── Gazebo/
│   │   ├── <a href="#file-script-gazebo-init-py">__init__.py</a>  [exported]
│   │   ├── <a href="#file-script-gazebo-ball-spawner-py">ball_spawner.py</a>  [exported]
│   │   ├── <a href="#file-script-gazebo-lidar-mapper-py">lidar_mapper.py</a>  [exported]
│   │   ├── <a href="#file-script-gazebo-maze-to-gazebo-py">maze_to_gazebo.py</a>  [exported]
│   │   ├── maze_world.sdf  [skipped]
│   │   ├── <a href="#file-script-gazebo-sensor-py">sensor.py</a>  [exported]
│   │   └── <a href="#file-script-gazebo-trajectory-tracer-py">trajectory_tracer.py</a>  [exported]
│   ├── Rviz/
│   │   ├── <a href="#file-script-rviz-init-py">__init__.py</a>  [exported]
│   │   ├── <a href="#file-script-rviz-camera-py">camera.py</a>  [exported]
│   │   ├── <a href="#file-script-rviz-ddmr-py">DDMR.py</a>  [exported]
│   │   ├── misi6.rviz  [skipped]
│   │   ├── <a href="#file-script-rviz-recorder-py">recorder.py</a>  [exported]
│   │   └── <a href="#file-script-rviz-rviz-py">rviz.py</a>  [exported]
│   ├── <a href="#file-script-init-py">__init__.py</a>  [exported]
│   └── <a href="#file-script-optimize-py">optimize.py</a>  [exported]
├── urdf/
│   ├── common_properties.urdf  [skipped]
│   ├── turtlebot3_burger_cam.urdf  [skipped]
│   ├── turtlebot3_burger.urdf  [skipped]
│   ├── turtlebot3_waffle_pi.urdf  [skipped]
│   └── turtlebot3_waffle.urdf  [skipped]
├── <a href="#file-main-py">main.py</a>  [exported]
└── maze_world.sdf  [skipped]
</pre>

## script/

### Controller/

<a id="file-script-controller-init-py"></a>

#### \_\_init\_\_.py

`script/Controller/__init__.py`

```python
"""Autonomous robot controller modules."""

from . import control

__all__ = [
    "control",
]
```

<a id="file-script-controller-ball-chaser-py"></a>

#### ball\_chaser.py

`script/Controller/ball_chaser.py`

```python

```

<a id="file-script-controller-control-py"></a>

#### control.py

`script/Controller/control.py`

```python
#!/usr/bin/env python3
"""Autonomous DDMR controller: LiDAR obstacle avoidance + Follow-The-Gap + FPV red ball chasing."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan


class BallChaserController(Node):
    """Chases red balls while using 360-degree LiDAR for safe maze navigation and obstacle avoidance."""

    def __init__(self) -> None:
        super().__init__("ddmr_control")

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_fpv/image", self._image_cb, qos_profile_sensor_data)

        self._latest_scan: Optional[LaserScan] = None
        self._ball_bearing: Optional[float] = None  # normalized [-1.0 (left), +1.0 (right)]
        self._ball_area: float = 0.0
        self._last_ball_time: float = 0.0

        # Tunable limits
        self.max_lin_vel = 0.24
        self.chase_lin_vel = 0.26
        self.max_ang_vel = 1.4
        self.safe_front_dist = 0.30
        self.critical_front_dist = 0.20

        self.create_timer(0.05, self._control_loop)  # 20 Hz
        self.get_logger().info("DDMR control node started (LiDAR navigation + red ball chasing).")

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _image_cb(self, msg: Image) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Red wraps around hue 0/180 in OpenCV HSV
        mask1 = cv2.inRange(hsv, np.array([0, 110, 70]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 110, 70]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < 120.0:
            return

        moments = cv2.moments(largest)
        if moments["m00"] <= 0:
            return

        cx = moments["m10"] / moments["m00"]
        # Normalized horizontal error: negative = ball is left, positive = ball is right
        self._ball_bearing = (cx - (msg.width / 2.0)) / (msg.width / 2.0)
        self._ball_area = area
        self._last_ball_time = self.get_clock().now().nanoseconds * 1e-9

    def _extract_lidar_sectors(self, scan: LaserScan) -> Tuple[float, float, float, float]:
        """Compute (front_min, left_avg, right_avg, best_gap_angle_rad) from LaserScan."""
        ranges = np.array(scan.ranges, dtype=np.float32)
        n = len(ranges)
        angles = scan.angle_min + np.arange(n, dtype=np.float32) * scan.angle_increment
        # Wrap angles into [-pi, +pi] where 0 = straight ahead, + = left, - = right
        angles = np.arctan2(np.sin(angles), np.cos(angles))

        valid = np.where(np.isfinite(ranges) & (ranges >= scan.range_min), ranges, scan.range_max)
        valid = np.clip(valid, scan.range_min, scan.range_max)

        front_mask = np.abs(angles) <= math.radians(32)
        left_mask = (angles > math.radians(32)) & (angles <= math.radians(105))
        right_mask = (angles < -math.radians(32)) & (angles >= -math.radians(105))

        front_min = float(np.min(valid[front_mask])) if np.any(front_mask) else scan.range_max
        left_avg = float(np.mean(valid[left_mask])) if np.any(left_mask) else scan.range_max
        right_avg = float(np.mean(valid[right_mask])) if np.any(right_mask) else scan.range_max

        # Follow-The-Gap in the forward +/-95 deg cone for smooth maze exploration
        cone_mask = np.abs(angles) <= math.radians(95)
        cone_ranges = valid[cone_mask]
        cone_angles = angles[cone_mask]

        if cone_ranges.size > 0:
            kernel = np.ones(7, dtype=np.float32) / 7.0
            smoothed = np.convolve(cone_ranges, kernel, mode="same")
            best_idx = int(np.argmax(smoothed))
            best_gap_angle = float(cone_angles[best_idx])
        else:
            best_gap_angle = 0.0

        return front_min, left_avg, right_avg, best_gap_angle

    def _control_loop(self) -> None:
        if self._latest_scan is None:
            return

        front_min, left_avg, right_avg, best_gap_angle = self._extract_lidar_sectors(self._latest_scan)
        now = self.get_clock().now().nanoseconds * 1e-9
        ball_visible = (self._ball_bearing is not None) and ((now - self._last_ball_time) < 0.6)

        cmd = Twist()

        # 1. Hard LiDAR wall-avoidance guard (unless actively closing in on a centered red ball)
        if front_min < self.critical_front_dist and not (ball_visible and abs(self._ball_bearing or 0.0) < 0.25):
            cmd.linear.x = -0.06
            cmd.angular.z = 1.0 if left_avg >= right_avg else -1.0
        elif front_min < self.safe_front_dist and not ball_visible:
            cmd.linear.x = 0.04
            cmd.angular.z = 1.1 if left_avg >= right_avg else -1.1
        elif ball_visible and self._ball_bearing is not None:
            # 2. Chase detected red ball while respecting LiDAR side walls
            ang_cmd = -1.65 * self._ball_bearing
            side_bias = float(np.clip((left_avg - right_avg) * 0.35, -0.45, 0.45))
            if front_min < 0.40:
                ang_cmd += side_bias

            cmd.angular.z = float(np.clip(ang_cmd, -self.max_ang_vel, self.max_ang_vel))
            speed_scale = max(0.35, 1.0 - 0.6 * abs(self._ball_bearing))
            cmd.linear.x = self.chase_lin_vel * speed_scale
        else:
            # 3. LiDAR Follow-The-Gap maze exploration until a ball enters view
            ang_cmd = float(np.clip(1.35 * best_gap_angle, -self.max_ang_vel, self.max_ang_vel))
            turn_slowdown = max(0.30, 1.0 - 0.55 * abs(ang_cmd) / self.max_ang_vel)
            cmd.linear.x = self.max_lin_vel * turn_slowdown
            cmd.angular.z = ang_cmd

        self.cmd_pub.publish(cmd)


def main() -> None:
    rclpy.init()
    node = BallChaserController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
```

### Gazebo/

<a id="file-script-gazebo-init-py"></a>

#### \_\_init\_\_.py

`script/Gazebo/__init__.py`

```python
"""Gazebo simulation world, sensor, mapping, and spawning modules."""

from . import sensor
from . import maze_to_gazebo
from . import ball_spawner
from . import trajectory_tracer
from . import lidar_mapper

__all__ = [
    "sensor",
    "maze_to_gazebo",
    "ball_spawner",
    "trajectory_tracer",
    "lidar_mapper",
]
```

<a id="file-script-gazebo-ball-spawner-py"></a>

#### ball\_spawner.py

`script/Gazebo/ball_spawner.py`

```python
#!/usr/bin/env python3
"""Spawn well-spaced red target balls inside free corridors of maze_image.webp."""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from typing import List, Tuple

from launch.actions import TimerAction
from launch_ros.actions import Node

import script.Gazebo.maze_to_gazebo as maze_to_gazebo

BALL_RADIUS = 0.085
BALL_MASS = 0.15


def build_ball_sdf(name: str, radius: float = BALL_RADIUS, mass: float = BALL_MASS) -> str:
    """Build a red target ball SDF 1.9 model."""
    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name=name)
    ET.SubElement(model, "static").text = "false"

    link = ET.SubElement(model, "link", name="ball_link")
    inertia_val = 0.4 * mass * (radius ** 2)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass").text = f"{mass:.4f}"
    inertia = ET.SubElement(inertial, "inertia")
    for tag in ("ixx", "iyy", "izz"):
        ET.SubElement(inertia, tag).text = f"{inertia_val:.6f}"
    for tag in ("ixy", "ixz", "iyz"):
        ET.SubElement(inertia, tag).text = "0"

    col = ET.SubElement(link, "collision", name="ball_collision")
    c_sph = ET.SubElement(ET.SubElement(col, "geometry"), "sphere")
    ET.SubElement(c_sph, "radius").text = f"{radius:.4f}"

    vis = ET.SubElement(link, "visual", name="ball_visual")
    v_sph = ET.SubElement(ET.SubElement(vis, "geometry"), "sphere")
    ET.SubElement(v_sph, "radius").text = f"{radius:.4f}"
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = "0.85 0.06 0.06 1"
    ET.SubElement(mat, "diffuse").text = "0.95 0.08 0.08 1"
    ET.SubElement(mat, "specular").text = "0.30 0.30 0.30 1"
    ET.SubElement(mat, "emissive").text = "0.10 0.0 0.0 1"

    return ET.tostring(sdf, encoding="unicode", xml_declaration=True)


def _select_ball_positions(
    count: int,
    min_from_entrance: float = 1.2,
    min_between_balls: float = 1.1,
) -> List[Tuple[float, float]]:
    """Pick corridor cell centers far from the entrance and spread out across the maze."""
    ex, ey = maze_to_gazebo.get_entrance_point()
    free_cells = maze_to_gazebo.get_free_cells()

    candidates = [
        (x, y)
        for (x, y) in free_cells
        if math.hypot(x - ex, y - ey) >= min_from_entrance
    ]
    random.shuffle(candidates)

    selected: List[Tuple[float, float]] = []
    for pos in candidates:
        if all(math.hypot(pos[0] - sx, pos[1] - sy) >= min_between_balls for sx, sy in selected):
            selected.append(pos)
            if len(selected) == count:
                return selected

    # Relax inter-ball spacing only if the maze is very small
    for pos in candidates:
        if pos not in selected:
            selected.append(pos)
            if len(selected) == count:
                break

    return selected


def create_spawn_actions(
    delay: float = 4.0,
    count: int = 5,
    world_name: str = "maze_world",
) -> List[TimerAction]:
    """Return ROS 2 launch TimerActions that spawn red balls inside open maze corridors."""
    positions = _select_ball_positions(count=count)
    actions: List[TimerAction] = []

    for idx, (bx, by) in enumerate(positions, start=1):
        ball_name = f"red_ball_{idx}"
        ball_xml = build_ball_sdf(ball_name)
        node = Node(
            package="ros_gz_sim",
            executable="create",
            arguments=[
                "-world", world_name,
                "-string", ball_xml,
                "-name", ball_name,
                "-x", f"{bx:.3f}",
                "-y", f"{by:.3f}",
                "-z", f"{BALL_RADIUS + 0.02:.3f}",
            ],
            output="screen",
        )
        actions.append(TimerAction(period=delay + 0.25 * (idx - 1), actions=[node]))

    return actions
```

<a id="file-script-gazebo-lidar-mapper-py"></a>

#### lidar\_mapper.py

`script/Gazebo/lidar_mapper.py`

```python
#!/usr/bin/env python3
"""Write-once, wall-only 3D LiDAR voxel mapper for crisp RViz2 visualization (/lidar_3d/map)."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
import tf2_ros


def _quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to a 3x3 float32 rotation matrix."""
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _extract_xyz(msg: PointCloud2) -> np.ndarray:
    """Extract (N, 3) float32 XYZ array from a PointCloud2 message using field offsets."""
    offsets: Dict[str, int] = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offsets):
        return np.empty((0, 3), dtype=np.float32)

    n_pts = msg.width * msg.height
    if n_pts == 0 or msg.point_step <= 0:
        return np.empty((0, 3), dtype=np.float32)

    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": msg.point_step,
        }
    )
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
    finite_mask = np.isfinite(xyz).all(axis=1)
    return xyz[finite_mask]


class WriteOnceLidarMapper(Node):
    """Accumulates wall-only 3D LiDAR hits into a deduplicated, write-once voxel map."""

    def __init__(self) -> None:
        super().__init__("lidar_mapper")
        self.declare_parameter("input_topic", "/lidar_3d/points")
        self.declare_parameter("output_topic", "/lidar_3d/map")
        self.declare_parameter("target_frame", "odom")
        self.declare_parameter("voxel_size", 0.035)
        self.declare_parameter("z_min", 0.08)   # Drops floor rings
        self.declare_parameter("z_max", 0.80)   # Keeps maze walls + balls
        self.declare_parameter("max_points", 180000)
        self.declare_parameter("publish_rate", 3.0)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.target_frame = str(self.get_parameter("target_frame").value)
        self.voxel_size = float(self.get_parameter("voxel_size").value)
        self.z_min = float(self.get_parameter("z_min").value)
        self.z_max = float(self.get_parameter("z_max").value)
        self.max_points = int(self.get_parameter("max_points").value)
        publish_rate = max(0.5, float(self.get_parameter("publish_rate").value))

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Write-once 3D voxel memory: once a wall voxel is recorded, it is never overwritten
        self._voxels: Set[Tuple[int, int, int]] = set()
        self._points: List[Tuple[float, float, float]] = []
        self._dirty: bool = False
        self._cached_msg: PointCloud2 | None = None

        self._fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]

        self.pub = self.create_publisher(PointCloud2, self.output_topic, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, self.input_topic, self._cloud_cb, qos_profile_sensor_data)
        self.create_timer(1.0 / publish_rate, self._publish_map)

        self.get_logger().info(
            f"Write-once LiDAR mapper active: {self.input_topic} -> {self.output_topic} "
            f"(voxel={self.voxel_size:.3f}m, z=[{self.z_min:.2f}, {self.z_max:.2f}]m)"
        )

    def _lookup_tf(self, src_frame: str, stamp):
        """Try exact frame_id first, then fall back to 'lds_link' for scoped Ignition frame IDs."""
        candidates = [src_frame] if src_frame == "lds_link" else [src_frame, "lds_link"]
        for frame in candidates:
            try:
                return self.tf_buffer.lookup_transform(
                    self.target_frame,
                    frame,
                    Time.from_msg(stamp),
                    timeout=Duration(seconds=0.05),
                )
            except tf2_ros.TransformException:
                try:
                    return self.tf_buffer.lookup_transform(self.target_frame, frame, Time())
                except tf2_ros.TransformException:
                    continue
        return None

    def _cloud_cb(self, msg: PointCloud2) -> None:
        if len(self._points) >= self.max_points:
            return

        src_frame = msg.header.frame_id or "lds_link"
        tf = self._lookup_tf(src_frame, msg.header.stamp)
        if tf is None:
            self.get_logger().warn(
                f"Waiting for TF {self.target_frame} -> {src_frame} (or lds_link)...",
                throttle_duration_sec=3.0,
            )
            return

        xyz_local = _extract_xyz(msg)
        if xyz_local.shape[0] == 0:
            return

        # Transform sensor points into fixed odom frame
        t = tf.transform.translation
        q = tf.transform.rotation
        rot = _quat_to_rot_matrix(q.x, q.y, q.z, q.w)
        trans = np.array([t.x, t.y, t.z], dtype=np.float32)
        xyz_world = xyz_local @ rot.T + trans

        # Wall-only height filter (removes ground rings)
        wall_mask = (xyz_world[:, 2] >= self.z_min) & (xyz_world[:, 2] <= self.z_max)
        wall_pts = xyz_world[wall_mask]
        if wall_pts.shape[0] == 0:
            return

        # Quantize to 3D voxel grid and deduplicate within this scan first
        inv_v = 1.0 / self.voxel_size
        vox = np.floor(wall_pts * inv_v).astype(np.int32)
        unique_vox = np.unique(vox, axis=0)

        half_v = 0.5 * self.voxel_size
        added = 0
        for ix, iy, iz in unique_vox.tolist():
            key = (ix, iy, iz)
            if key in self._voxels:
                continue  # Write-once: never overwrite or restack existing walls
            self._voxels.add(key)
            self._points.append((
                ix * self.voxel_size + half_v,
                iy * self.voxel_size + half_v,
                iz * self.voxel_size + half_v,
            ))
            added += 1
            if len(self._points) >= self.max_points:
                break

        if added > 0:
            self._dirty = True
    def _publish_map(self) -> None:
        if not self._points:
            return

        if self._dirty or self._cached_msg is None:
            pts_arr = np.asarray(self._points, dtype=np.float32)
            out = PointCloud2()
            out.header.frame_id = self.target_frame
            out.height = 1
            out.width = pts_arr.shape[0]
            out.fields = self._fields
            out.is_bigendian = False
            out.point_step = 12
            out.row_step = 12 * pts_arr.shape[0]
            out.is_dense = True
            out.data = pts_arr.tobytes()
            self._cached_msg = out
            self._dirty = False

        self._cached_msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self._cached_msg)


def main() -> None:
    rclpy.init()
    node = WriteOnceLidarMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

<a id="file-script-gazebo-maze-to-gazebo-py"></a>

#### maze\_to\_gazebo.py

`script/Gazebo/maze_to_gazebo.py`

```python
#!/usr/bin/env python3
"""Parse Image/maze_image.webp into an expanded, seamlessly stitched brick-wall Gazebo world."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple, Union

import cv2
import numpy as np

import script.Gazebo.sensor as sensor

BASE_DIR = Path(__file__).resolve().parents[2]
IMAGE_DIR = BASE_DIR / "Image"
MAZE_IMAGE_PATH = IMAGE_DIR / "maze_image.webp"
WALL_TEXTURE_PATH = IMAGE_DIR / "texture_wall.png"
DEFAULT_WORLD_PATH = BASE_DIR / "maze_world.sdf"

# Expanded maze dimensions (roomy corridors for TurtleBot3 Burger + crisp stitched bricks)
CELL_SIZE = 1.20        # meters between adjacent wall centerlines
WALL_THICKNESS = 0.10   # meters
WALL_HEIGHT = 0.75      # meters


@dataclass(frozen=True)
class MazeLayout:
    """Parsed grid topology of thin horizontal/vertical walls and openings."""

    rows: int
    cols: int
    h_walls: Tuple[Tuple[int, int], ...]  # (row_line_idx [0..rows], col_idx [0..cols-1])
    v_walls: Tuple[Tuple[int, int], ...]  # (row_idx [0..rows-1], col_line_idx [0..cols])
    entrance_cell: Tuple[int, int]        # (row_idx, col_idx)
    exit_cell: Tuple[int, int]            # (row_idx, col_idx)


_CACHED_LAYOUT: Optional[MazeLayout] = None


def _resolve_maze_image() -> Optional[Path]:
    if MAZE_IMAGE_PATH.exists():
        return MAZE_IMAGE_PATH
    if not IMAGE_DIR.exists():
        return None
    for pattern in ("*maze*.webp", "*maze*.png", "*maze*.jpg", "*.webp", "*.png", "*.jpg"):
        for candidate in sorted(IMAGE_DIR.glob(pattern)):
            if "texture" not in candidate.name.lower():
                return candidate
    return None


def _find_line_peaks(projection: np.ndarray, min_val: float = 0.15, min_dist: int = 16) -> List[int]:
    idx = np.where(projection >= min_val)[0]
    if idx.size == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > min_dist)[0] + 1)
    return [int(np.round(np.mean(g))) for g in groups]


def _parse_maze_image(img_path: Path) -> Optional[MazeLayout]:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    # Keep only black maze lines (ignores white background and red arrows)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    black = (b < 80) & (g < 80) & (r < 80)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
    img_h, img_w = black.shape
    maze_mask = np.zeros_like(black)
    for lbl in range(1, num_labels):
        _, _, bw, bh, area = stats[lbl]
        if bw < img_w * 0.98 and bh < img_h * 0.98 and area >= 100:
            maze_mask |= (labels == lbl)

    ys, xs = np.where(maze_mask) if np.any(maze_mask) else np.where(black)
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = (maze_mask if np.any(maze_mask) else black)[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape

    min_gap = max(12, min(ch, cw) // 25)
    r_lines = _find_line_peaks(crop.mean(axis=1), min_val=0.15, min_dist=min_gap)
    c_lines = _find_line_peaks(crop.mean(axis=0), min_val=0.15, min_dist=min_gap)

    if len(r_lines) < 3 or len(c_lines) < 3:
        return None

    rows = len(r_lines) - 1
    cols = len(c_lines) - 1
    band_half = max(2, min(ch, cw) // 140)

    h_walls: List[Tuple[int, int]] = []
    for r_idx, ry in enumerate(r_lines):
        for c_idx in range(cols):
            cx0, cx1 = c_lines[c_idx], c_lines[c_idx + 1]
            margin = max(2, int((cx1 - cx0) * 0.20))
            band = crop[max(0, ry - band_half) : min(ch, ry + band_half + 1), cx0 + margin : cx1 - margin]
            if band.size > 0 and float(band.any(axis=0).mean()) > 0.60:
                h_walls.append((r_idx, c_idx))

    v_walls: List[Tuple[int, int]] = []
    for c_idx, cx in enumerate(c_lines):
        for r_idx in range(rows):
            ry0, ry1 = r_lines[r_idx], r_lines[r_idx + 1]
            margin = max(2, int((ry1 - ry0) * 0.20))
            band = crop[ry0 + margin : ry1 - margin, max(0, cx - band_half) : min(cw, cx + band_half + 1)]
            if band.size > 0 and float(band.any(axis=1).mean()) > 0.60:
                v_walls.append((r_idx, c_idx))

    v_set = set(v_walls)
    left_open = [r_idx for r_idx in range(rows) if (r_idx, 0) not in v_set]
    right_open = [r_idx for r_idx in range(rows) if (r_idx, cols) not in v_set]

    entrance_cell = (left_open[0], 0) if left_open else (0, 0)
    exit_cell = (right_open[-1], cols - 1) if right_open else (rows - 1, cols - 1)

    return MazeLayout(
        rows=rows,
        cols=cols,
        h_walls=tuple(h_walls),
        v_walls=tuple(v_walls),
        entrance_cell=entrance_cell,
        exit_cell=exit_cell,
    )


def _default_fallback_layout() -> MazeLayout:
    rows, cols = 6, 6
    h_walls = [(0, c) for c in range(cols)] + [(rows, c) for c in range(cols)]
    v_walls = [(r, 0) for r in range(rows) if r != 1] + [(r, cols) for r in range(rows) if r != rows - 2]
    return MazeLayout(
        rows=rows,
        cols=cols,
        h_walls=tuple(h_walls),
        v_walls=tuple(v_walls),
        entrance_cell=(1, 0),
        exit_cell=(rows - 2, cols - 1),
    )


def get_maze_layout(image_path: Optional[Path] = None) -> MazeLayout:
    """Load and cache the parsed maze layout from Image/maze_image.webp."""
    global _CACHED_LAYOUT
    if image_path is None and _CACHED_LAYOUT is not None:
        return _CACHED_LAYOUT

    src = image_path or _resolve_maze_image()
    layout = _parse_maze_image(src) if src is not None else None
    if layout is None:
        layout = _default_fallback_layout()

    if image_path is None:
        _CACHED_LAYOUT = layout
    return layout


def _cell_center_world(row: int, col: int, layout: MazeLayout) -> Tuple[float, float]:
    """Convert grid cell (row, col) to world (x, y) centered around (0, 0)."""
    x = (col - layout.cols / 2.0 + 0.5) * CELL_SIZE
    y = (layout.rows / 2.0 - row - 0.5) * CELL_SIZE
    return x, y


def get_free_cells() -> List[Tuple[float, float]]:
    """Return world (x, y) center coordinates of all corridor cells inside the maze."""
    layout = get_maze_layout()
    return [
        _cell_center_world(r, c, layout)
        for r in range(layout.rows)
        for c in range(layout.cols)
    ]


def get_entrance_point() -> Tuple[float, float]:
    """Return world (x, y) at the entrance opening detected from maze_image.webp."""
    layout = get_maze_layout()
    return _cell_center_world(layout.entrance_cell[0], layout.entrance_cell[1], layout)


def get_exit_point() -> Tuple[float, float]:
    """Return world (x, y) at the exit opening detected from maze_image.webp."""
    layout = get_maze_layout()
    return _cell_center_world(layout.exit_cell[0], layout.exit_cell[1], layout)


def _add_wall_material(visual_el: ET.Element, texture_uri: Optional[str]) -> None:
    mat = ET.SubElement(visual_el, "material")
    if texture_uri:
        ET.SubElement(mat, "ambient").text = "0.80 0.80 0.80 1"
        ET.SubElement(mat, "diffuse").text = "1.0 1.0 1.0 1"
        ET.SubElement(mat, "specular").text = "0.10 0.10 0.10 1"
        pbr = ET.SubElement(mat, "pbr")
        metal = ET.SubElement(pbr, "metal")
        ET.SubElement(metal, "albedo_map").text = texture_uri
        ET.SubElement(metal, "roughness").text = "0.88"
        ET.SubElement(metal, "metalness").text = "0.0"
    else:
        ET.SubElement(mat, "ambient").text = "0.45 0.18 0.12 1"
        ET.SubElement(mat, "diffuse").text = "0.60 0.24 0.16 1"
        ET.SubElement(mat, "specular").text = "0.10 0.10 0.10 1"


def _add_stitched_box(
    link_el: ET.Element,
    name: str,
    cx: float,
    cy: float,
    size_x: float,
    size_y: float,
    texture_uri: Optional[str],
) -> None:
    """Add one flush stitched brick box (panel or corner post)."""
    cz = WALL_HEIGHT / 2.0
    pose_txt = f"{cx:.4f} {cy:.4f} {cz:.4f} 0 0 0"
    size_txt = f"{size_x:.4f} {size_y:.4f} {WALL_HEIGHT:.4f}"

    col_el = ET.SubElement(link_el, "collision", name=f"{name}_col")
    ET.SubElement(col_el, "pose").text = pose_txt
    ET.SubElement(ET.SubElement(ET.SubElement(col_el, "geometry"), "box"), "size").text = size_txt

    vis_el = ET.SubElement(link_el, "visual", name=f"{name}_vis")
    ET.SubElement(vis_el, "pose").text = pose_txt
    ET.SubElement(ET.SubElement(ET.SubElement(vis_el, "geometry"), "box"), "size").text = size_txt
    _add_wall_material(vis_el, texture_uri)


def generate_maze_sdf(
    output_path: Union[Path, str] = DEFAULT_WORLD_PATH,
    maze_image: Optional[Path] = None,
    profile=None,
) -> Path:
    """Build (or reuse cached) 286-wall maze_world.sdf with centered top-down camera."""
    from script import optimize

    prof = profile or optimize.get_profile("balanced")
    out_path = Path(output_path)
    img_path = Path(maze_image) if maze_image is not None else MAZE_IMAGE_PATH

    cache_key = optimize.compute_maze_cache_key(
        maze_image=img_path,
        texture_path=WALL_TEXTURE_PATH,
        cell_size=CELL_SIZE,
        wall_thickness=WALL_THICKNESS,
        wall_height=WALL_HEIGHT,
        profile=prof,
    )
    if optimize.is_maze_cache_valid(out_path, cache_key):
        print(f"[maze_to_gazebo] Cache hit ({prof.name}) -> reusing {out_path}")
        return out_path

    layout = get_maze_layout(image_path=maze_image)
    texture_uri = optimize.prepare_cached_wall_texture(WALL_TEXTURE_PATH, prof.wall_texture_max_px)

    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="maze_world")

    # DART physics configuration
    physics = ET.SubElement(world, "physics", name="dart_physics", type="ignored")
    ET.SubElement(physics, "max_step_size").text = f"{prof.physics_step_size:.4f}"
    ET.SubElement(physics, "real_time_factor").text = "1.0"
    ET.SubElement(physics, "real_time_update_rate").text = str(prof.physics_update_rate)

    # Core Ignition Gazebo 6 world plugins
    for filename, name in (
        ("ignition-gazebo-physics-system", "ignition::gazebo::systems::Physics"),
        ("ignition-gazebo-user-commands-system", "ignition::gazebo::systems::UserCommands"),
        ("ignition-gazebo-scene-broadcaster-system", "ignition::gazebo::systems::SceneBroadcaster"),
    ):
        ET.SubElement(world, "plugin", filename=filename, name=name)

    # Scene & directional sun light
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.55 0.55 0.55 1"
    ET.SubElement(scene, "background").text = "0.78 0.82 0.88 1"
    ET.SubElement(scene, "shadows").text = "true" if prof.enable_shadows else "false"

    sun = ET.SubElement(world, "light", type="directional", name="sun")
    ET.SubElement(sun, "cast_shadows").text = "true" if prof.enable_shadows else "false"
    ET.SubElement(sun, "pose").text = "0 0 12 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.85 0.85 0.85 1"
    ET.SubElement(sun, "specular").text = "0.2 0.2 0.2 1"
    ET.SubElement(sun, "direction").text = "-0.4 0.2 -0.9"

    # Ground plane
    ground = ET.SubElement(world, "model", name="ground_plane")
    ET.SubElement(ground, "static").text = "true"
    g_link = ET.SubElement(ground, "link", name="ground_link")

    g_col = ET.SubElement(g_link, "collision", name="ground_collision")
    g_cplane = ET.SubElement(ET.SubElement(g_col, "geometry"), "plane")
    ET.SubElement(g_cplane, "normal").text = "0 0 1"
    ET.SubElement(g_cplane, "size").text = "60 60"
    g_ode = ET.SubElement(ET.SubElement(ET.SubElement(g_col, "surface"), "friction"), "ode")
    ET.SubElement(g_ode, "mu").text = "1.0"
    ET.SubElement(g_ode, "mu2").text = "1.0"

    g_vis = ET.SubElement(g_link, "visual", name="ground_visual")
    g_vplane = ET.SubElement(ET.SubElement(g_vis, "geometry"), "plane")
    ET.SubElement(g_vplane, "normal").text = "0 0 1"
    ET.SubElement(g_vplane, "size").text = "60 60"
    g_mat = ET.SubElement(g_vis, "material")
    ET.SubElement(g_mat, "ambient").text = "0.78 0.78 0.80 1"
    ET.SubElement(g_mat, "diffuse").text = "0.82 0.82 0.84 1"
    ET.SubElement(g_mat, "specular").text = "0.05 0.05 0.05 1"

    # Seamlessly stitched modular brick walls + corner posts (all 286 boxes preserved)
    maze_model = ET.SubElement(world, "model", name="maze_walls")
    ET.SubElement(maze_model, "static").text = "true"
    wall_link = ET.SubElement(maze_model, "link", name="walls_link")

    panel_len = CELL_SIZE - WALL_THICKNESS
    active_joints: Set[Tuple[int, int]] = set()

    for idx, (r_line, c_idx) in enumerate(layout.h_walls):
        cx = (c_idx - layout.cols / 2.0 + 0.5) * CELL_SIZE
        cy = (layout.rows / 2.0 - r_line) * CELL_SIZE
        _add_stitched_box(wall_link, f"h_wall_{idx}", cx, cy, panel_len, WALL_THICKNESS, texture_uri)
        active_joints.add((r_line, c_idx))
        active_joints.add((r_line, c_idx + 1))

    for idx, (r_idx, c_line) in enumerate(layout.v_walls):
        cx = (c_line - layout.cols / 2.0) * CELL_SIZE
        cy = (layout.rows / 2.0 - r_idx - 0.5) * CELL_SIZE
        _add_stitched_box(wall_link, f"v_wall_{idx}", cx, cy, WALL_THICKNESS, panel_len, texture_uri)
        active_joints.add((r_idx, c_line))
        active_joints.add((r_idx + 1, c_line))

    for idx, (r_line, c_line) in enumerate(sorted(active_joints)):
        px = (c_line - layout.cols / 2.0) * CELL_SIZE
        py = (layout.rows / 2.0 - r_line) * CELL_SIZE
        _add_stitched_box(wall_link, f"post_{idx}", px, py, WALL_THICKNESS, WALL_THICKNESS, texture_uri)

    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(out_path, encoding="utf-8", xml_declaration=True)

    # Inject Ignition Gazebo 6 Sensors (Ogre2) and IMU plugins via sensor.py
    sensor.ensure_world_sensor_plugins(out_path)

    # Inject centered top-down camera & apply shadow/physics optimizations via optimize.py
    cam_z = optimize.inject_overhead_camera_and_optimize_world(
        world_sdf_path=out_path,
        rows=layout.rows,
        cols=layout.cols,
        cell_size=CELL_SIZE,
        wall_thickness=WALL_THICKNESS,
        wall_height=WALL_HEIGHT,
        profile=prof,
    )
    optimize.save_maze_cache(out_path, cache_key, layout.rows, layout.cols, cam_z)

    total_panels = len(layout.h_walls) + len(layout.v_walls)
    print(
        f"[maze_to_gazebo] Built {layout.rows}x{layout.cols} maze "
        f"({total_panels} panels + {len(active_joints)} posts, top cam Z={cam_z:.2f}m) -> {out_path}"
    )
    return out_path


if __name__ == "__main__":
    generate_maze_sdf()
```

<a id="file-script-gazebo-sensor-py"></a>

#### sensor.py

`script/Gazebo/sensor.py`

```python
#!/usr/bin/env python3
"""Modular 2D + MOGI-ROS 3D LiDAR and RGB-D sensor suite for Ignition Gazebo 6."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

MESH_SCALE_MM = "0.001 0.001 0.001"
HALF_PI = math.pi / 2.0


@dataclass(frozen=True)
class SensorConfig:
    """Reusable sensor configuration for TurtleBot3-Burger-class DDMR."""

    enable_lidar: bool = True
    enable_3d_lidar: bool = True
    enable_fpv_camera: bool = True
    enable_tpv_camera: bool = True
    enable_imu: bool = True

    # 2D Navigation LiDAR (pure 0-deg horizontal plane for control.py -> /scan)
    lidar_frame: str = "lds_link"
    lidar_pose: Tuple[float, float, float, float, float, float] = (-0.032, 0.0, 0.182, 0.0, 0.0, 0.0)
    lidar_topic: str = "/scan"
    lidar_samples: int = 360
    lidar_min_range: float = 0.12
    lidar_max_range: float = 3.5
    lidar_update_rate: float = 10.0

    # 3D Visual LiDAR (exact MOGI-ROS Week 5-6 vertical geometry -> /lidar_3d/points)
    lidar_3d_topic: str = "/lidar_3d"
    lidar_3d_points_topic: str = "/lidar_3d/points"
    lidar_3d_h_samples: int = 640
    lidar_3d_v_samples: int = 32
    lidar_3d_v_min_angle: float = -0.5353  # -30.67 deg (clean concentric floor rings)
    lidar_3d_v_max_angle: float = 0.1862   # +10.67 deg (crisp wall scanlines)
    lidar_3d_min_range: float = 0.25       # Clears TurtleBot3 chassis (no self-hits)
    lidar_3d_max_range: float = 10.0
    lidar_3d_update_rate: float = 8.0

    # IMU mounted inside chassis center
    imu_frame: str = "imu_link"
    imu_pose: Tuple[float, float, float, float, float, float] = (-0.032, 0.0, 0.078, 0.0, 0.0, 0.0)
    imu_topic: str = "/imu"
    imu_update_rate: float = 50.0

    # FPV RGB-D camera
    enable_fpv_rgbd: bool = True
    fpv_frame: str = "camera_fpv_link"
    fpv_optical_frame: str = "camera_fpv_optical_link"
    fpv_pose: Tuple[float, float, float, float, float, float] = (0.048, 0.0, 0.135, 0.0, 0.0, 0.0)
    fpv_topic_prefix: str = "/camera_fpv"
    fpv_image_topic: str = "/camera_fpv/image"
    fpv_depth_topic: str = "/camera_fpv/depth_image"
    fpv_points_topic: str = "/camera_fpv/points"
    fpv_info_topic: str = "/camera_fpv/camera_info"
    fpv_width: int = 480
    fpv_height: int = 360
    fpv_fov: float = 1.22
    fpv_update_rate: float = 15.0

    # TPV chase camera
    tpv_frame: str = "camera_tpv_link"
    tpv_pose: Tuple[float, float, float, float, float, float] = (-0.48, 0.0, 0.38, 0.0, 0.42, 0.0)
    tpv_image_topic: str = "/camera_tpv/image"
    tpv_info_topic: str = "/camera_tpv/camera_info"
    tpv_width: int = 480
    tpv_height: int = 360
    tpv_fov: float = 1.25
    tpv_update_rate: float = 12.0


def _pose_str(pose: Tuple[float, float, float, float, float, float]) -> str:
    return " ".join(f"{v:.6f}" for v in pose)


def _add_material(visual_el: ET.Element, ambient: str, diffuse: str, specular: str = "0.1 0.1 0.1 1") -> None:
    mat = ET.SubElement(visual_el, "material")
    ET.SubElement(mat, "ambient").text = ambient
    ET.SubElement(mat, "diffuse").text = diffuse
    ET.SubElement(mat, "specular").text = specular
    ET.SubElement(mat, "emissive").text = "0 0 0 1"


def _add_fixed_joint(model_el: ET.Element, name: str, parent: str, child: str) -> None:
    joint = ET.SubElement(model_el, "joint", name=name, type="fixed")
    ET.SubElement(joint, "parent").text = parent
    ET.SubElement(joint, "child").text = child


def _add_small_inertial(link_el: ET.Element, mass: float, i_diag: float) -> None:
    inertial = ET.SubElement(link_el, "inertial")
    ET.SubElement(inertial, "mass").text = f"{mass:.6f}"
    inertia = ET.SubElement(inertial, "inertia")
    ET.SubElement(inertia, "ixx").text = f"{i_diag:.8f}"
    ET.SubElement(inertia, "ixy").text = "0"
    ET.SubElement(inertia, "ixz").text = "0"
    ET.SubElement(inertia, "iyy").text = f"{i_diag:.8f}"
    ET.SubElement(inertia, "iyz").text = "0"
    ET.SubElement(inertia, "izz").text = f"{i_diag:.8f}"


def ensure_world_sensor_plugins(world_sdf_path: Union[Path, str]) -> None:
    """Idempotently ensure Ignition Gazebo 6 Sensors (Ogre2) and IMU plugins exist in a world SDF."""
    sdf_path = Path(world_sdf_path)
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    world = root.find("world")
    if world is None:
        return

    existing_plugins = {
        (p.attrib.get("filename", ""), p.attrib.get("name", ""))
        for p in world.findall("plugin")
    }

    sensors_key = ("ignition-gazebo-sensors-system", "ignition::gazebo::systems::Sensors")
    if sensors_key not in existing_plugins:
        sensors_plugin = ET.SubElement(world, "plugin", filename=sensors_key[0], name=sensors_key[1])
        ET.SubElement(sensors_plugin, "render_engine").text = "ogre2"

    imu_key = ("ignition-gazebo-imu-system", "ignition::gazebo::systems::Imu")
    if imu_key not in existing_plugins:
        ET.SubElement(world, "plugin", filename=imu_key[0], name=imu_key[1])

    ET.indent(root, space="  ")
    tree.write(sdf_path, encoding="utf-8", xml_declaration=True)


def attach_lidar(
    model_el: ET.Element,
    sensors_dir: Path,
    parent_link: str = "base_link",
    config: Optional[SensorConfig] = None,
) -> None:
    """Attach LDS-01 housing, 2D navigation LiDAR (/scan), and MOGI-ROS 3D LiDAR (/lidar_3d/points)."""
    cfg = config or SensorConfig()
    link = ET.SubElement(model_el, "link", name=cfg.lidar_frame)
    ET.SubElement(link, "pose").text = _pose_str(cfg.lidar_pose)
    _add_small_inertial(link, mass=0.114, i_diag=1.0e-4)

    visual = ET.SubElement(link, "visual", name="lds_visual")
    v_geom = ET.SubElement(visual, "geometry")
    lds_mesh = sensors_dir / "lds.stl"
    if lds_mesh.exists():
        mesh = ET.SubElement(v_geom, "mesh")
        ET.SubElement(mesh, "uri").text = lds_mesh.resolve().as_uri()
        ET.SubElement(mesh, "scale").text = MESH_SCALE_MM
    else:
        cyl = ET.SubElement(v_geom, "cylinder")
        ET.SubElement(cyl, "radius").text = "0.035"
        ET.SubElement(cyl, "length").text = "0.0315"
    _add_material(visual, ambient="0.15 0.15 0.18 1", diffuse="0.20 0.20 0.24 1")

    collision = ET.SubElement(link, "collision", name="lds_collision")
    c_cyl = ET.SubElement(ET.SubElement(collision, "geometry"), "cylinder")
    ET.SubElement(c_cyl, "radius").text = "0.035"
    ET.SubElement(c_cyl, "length").text = "0.0315"

    # 1. Pure 2D Horizontal LiDAR (/scan) for navigation controller
    sensor_2d = ET.SubElement(link, "sensor", name="gpu_lidar", type="gpu_lidar")
    ET.SubElement(sensor_2d, "pose").text = "0 0 0.012 0 0 0"
    ET.SubElement(sensor_2d, "topic").text = cfg.lidar_topic
    ET.SubElement(sensor_2d, "update_rate").text = f"{cfg.lidar_update_rate:.1f}"
    ET.SubElement(sensor_2d, "always_on").text = "true"
    ET.SubElement(sensor_2d, "visualize").text = "false"
    ET.SubElement(sensor_2d, "ignition_frame_id").text = cfg.lidar_frame

    lidar_2d = ET.SubElement(sensor_2d, "lidar")
    scan_2d = ET.SubElement(lidar_2d, "scan")
    h2d = ET.SubElement(scan_2d, "horizontal")
    ET.SubElement(h2d, "samples").text = str(cfg.lidar_samples)
    ET.SubElement(h2d, "resolution").text = "1"
    ET.SubElement(h2d, "min_angle").text = f"{-math.pi:.6f}"
    ET.SubElement(h2d, "max_angle").text = f"{math.pi:.6f}"
    v2d = ET.SubElement(scan_2d, "vertical")
    ET.SubElement(v2d, "samples").text = "1"
    ET.SubElement(v2d, "resolution").text = "1"
    ET.SubElement(v2d, "min_angle").text = "0.0"
    ET.SubElement(v2d, "max_angle").text = "0.0"
    r2d = ET.SubElement(lidar_2d, "range")
    ET.SubElement(r2d, "min").text = f"{cfg.lidar_min_range:.3f}"
    ET.SubElement(r2d, "max").text = f"{cfg.lidar_max_range:.3f}"
    ET.SubElement(r2d, "resolution").text = "0.015"

    # 2. MOGI-ROS 3D Visual LiDAR (/lidar_3d/points)
    if cfg.enable_3d_lidar:
        sensor_3d = ET.SubElement(link, "sensor", name="gpu_lidar_3d", type="gpu_lidar")
        ET.SubElement(sensor_3d, "pose").text = "0 0 0.015 0 0 0"
        ET.SubElement(sensor_3d, "topic").text = cfg.lidar_3d_topic
        ET.SubElement(sensor_3d, "update_rate").text = f"{cfg.lidar_3d_update_rate:.1f}"
        ET.SubElement(sensor_3d, "always_on").text = "true"
        ET.SubElement(sensor_3d, "visualize").text = "false"
        ET.SubElement(sensor_3d, "ignition_frame_id").text = cfg.lidar_frame

        lidar_3d = ET.SubElement(sensor_3d, "lidar")
        scan_3d = ET.SubElement(lidar_3d, "scan")
        h3d = ET.SubElement(scan_3d, "horizontal")
        ET.SubElement(h3d, "samples").text = str(cfg.lidar_3d_h_samples)
        ET.SubElement(h3d, "resolution").text = "1"
        ET.SubElement(h3d, "min_angle").text = f"{-math.pi:.6f}"
        ET.SubElement(h3d, "max_angle").text = f"{math.pi:.6f}"
        v3d = ET.SubElement(scan_3d, "vertical")
        ET.SubElement(v3d, "samples").text = str(cfg.lidar_3d_v_samples)
        ET.SubElement(v3d, "resolution").text = "1"
        ET.SubElement(v3d, "min_angle").text = f"{cfg.lidar_3d_v_min_angle:.4f}"
        ET.SubElement(v3d, "max_angle").text = f"{cfg.lidar_3d_v_max_angle:.4f}"
        r3d = ET.SubElement(lidar_3d, "range")
        ET.SubElement(r3d, "min").text = f"{cfg.lidar_3d_min_range:.3f}"
        ET.SubElement(r3d, "max").text = f"{cfg.lidar_3d_max_range:.3f}"
        ET.SubElement(r3d, "resolution").text = "0.01"

    _add_fixed_joint(model_el, "lds_joint", parent_link, cfg.lidar_frame)


def attach_cameras(
    model_el: ET.Element,
    sensors_dir: Path,
    parent_link: str = "base_link",
    config: Optional[SensorConfig] = None,
) -> None:
    """Attach FPV RGB-D camera and TPV chase camera to the DDMR model."""
    cfg = config or SensorConfig()

    if cfg.enable_fpv_camera:
        fpv_link = ET.SubElement(model_el, "link", name=cfg.fpv_frame)
        ET.SubElement(fpv_link, "pose").text = _pose_str(cfg.fpv_pose)
        _add_small_inertial(fpv_link, mass=0.015, i_diag=1.0e-6)

        fpv_vis = ET.SubElement(fpv_link, "visual", name="camera_fpv_visual")
        box = ET.SubElement(ET.SubElement(fpv_vis, "geometry"), "box")
        ET.SubElement(box, "size").text = "0.020 0.045 0.020"
        _add_material(fpv_vis, ambient="0.08 0.08 0.10 1", diffuse="0.12 0.12 0.15 1")

        sensor_type = "rgbd_camera" if cfg.enable_fpv_rgbd else "camera"
        fpv_sensor = ET.SubElement(fpv_link, "sensor", name="camera_fpv", type=sensor_type)
        ET.SubElement(fpv_sensor, "pose").text = "0.015 0 0 0 0 0"
        ET.SubElement(fpv_sensor, "topic").text = (
            cfg.fpv_topic_prefix if cfg.enable_fpv_rgbd else cfg.fpv_image_topic
        )
        ET.SubElement(fpv_sensor, "update_rate").text = f"{cfg.fpv_update_rate:.1f}"
        ET.SubElement(fpv_sensor, "always_on").text = "true"
        ET.SubElement(fpv_sensor, "visualize").text = "false"
        ET.SubElement(fpv_sensor, "ignition_frame_id").text = cfg.fpv_frame

        cam = ET.SubElement(fpv_sensor, "camera")
        ET.SubElement(cam, "camera_info_topic").text = cfg.fpv_info_topic
        ET.SubElement(cam, "horizontal_fov").text = f"{cfg.fpv_fov:.4f}"
        img = ET.SubElement(cam, "image")
        ET.SubElement(img, "width").text = str(cfg.fpv_width)
        ET.SubElement(img, "height").text = str(cfg.fpv_height)
        ET.SubElement(img, "format").text = "R8G8B8"
        clip = ET.SubElement(cam, "clip")
        ET.SubElement(clip, "near").text = "0.05"
        ET.SubElement(clip, "far").text = "15.0"

        _add_fixed_joint(model_el, "camera_fpv_joint", parent_link, cfg.fpv_frame)

    if cfg.enable_tpv_camera:
        tpv_link = ET.SubElement(model_el, "link", name=cfg.tpv_frame)
        ET.SubElement(tpv_link, "pose").text = _pose_str(cfg.tpv_pose)
        _add_small_inertial(tpv_link, mass=0.001, i_diag=1.0e-6)

        tpv_sensor = ET.SubElement(tpv_link, "sensor", name="camera_tpv", type="camera")
        ET.SubElement(tpv_sensor, "pose").text = "0 0 0 0 0 0"
        ET.SubElement(tpv_sensor, "topic").text = cfg.tpv_image_topic
        ET.SubElement(tpv_sensor, "update_rate").text = f"{cfg.tpv_update_rate:.1f}"
        ET.SubElement(tpv_sensor, "always_on").text = "true"
        ET.SubElement(tpv_sensor, "visualize").text = "false"
        ET.SubElement(tpv_sensor, "ignition_frame_id").text = cfg.tpv_frame

        cam = ET.SubElement(tpv_sensor, "camera")
        ET.SubElement(cam, "camera_info_topic").text = cfg.tpv_info_topic
        ET.SubElement(cam, "horizontal_fov").text = f"{cfg.tpv_fov:.4f}"
        img = ET.SubElement(cam, "image")
        ET.SubElement(img, "width").text = str(cfg.tpv_width)
        ET.SubElement(img, "height").text = str(cfg.tpv_height)
        ET.SubElement(img, "format").text = "R8G8B8"
        clip = ET.SubElement(cam, "clip")
        ET.SubElement(clip, "near").text = "0.05"
        ET.SubElement(clip, "far").text = "30.0"

        _add_fixed_joint(model_el, "camera_tpv_joint", parent_link, cfg.tpv_frame)


def attach_imu(
    model_el: ET.Element,
    parent_link: str = "base_link",
    config: Optional[SensorConfig] = None,
) -> None:
    """Attach IMU link and Ignition imu sensor."""
    cfg = config or SensorConfig()
    imu_link = ET.SubElement(model_el, "link", name=cfg.imu_frame)
    ET.SubElement(imu_link, "pose").text = _pose_str(cfg.imu_pose)
    _add_small_inertial(imu_link, mass=0.005, i_diag=1.0e-6)

    imu_sensor = ET.SubElement(imu_link, "sensor", name="imu_sensor", type="imu")
    ET.SubElement(imu_sensor, "topic").text = cfg.imu_topic
    ET.SubElement(imu_sensor, "update_rate").text = f"{cfg.imu_update_rate:.1f}"
    ET.SubElement(imu_sensor, "always_on").text = "true"
    ET.SubElement(imu_sensor, "visualize").text = "false"
    ET.SubElement(imu_sensor, "ignition_frame_id").text = cfg.imu_frame

    _add_fixed_joint(model_el, "imu_joint", parent_link, cfg.imu_frame)


def attach_all_sensors(
    model_el: ET.Element,
    base_dir: Path,
    parent_link: str = "base_link",
    config: Optional[SensorConfig] = None,
) -> None:
    """Attach all enabled sensors to the DDMR model XML element."""
    cfg = config or SensorConfig()
    sensors_dir = Path(base_dir) / "meshes" / "sensors"

    if cfg.enable_lidar:
        attach_lidar(model_el, sensors_dir, parent_link=parent_link, config=cfg)
    if cfg.enable_fpv_camera or cfg.enable_tpv_camera:
        attach_cameras(model_el, sensors_dir, parent_link=parent_link, config=cfg)
    if cfg.enable_imu:
        attach_imu(model_el, parent_link=parent_link, config=cfg)


def get_static_tf_specs(
    config: Optional[SensorConfig] = None,
    root_frame: str = "base_footprint",
) -> List[Tuple[str, str, Tuple[float, float, float, float, float, float]]]:
    """Return static TF specs (parent, child, (x, y, z, r, p, y)) for all enabled sensors."""
    cfg = config or SensorConfig()
    specs: List[Tuple[str, str, Tuple[float, float, float, float, float, float]]] = []
    if cfg.enable_lidar:
        specs.append((root_frame, cfg.lidar_frame, cfg.lidar_pose))
    if cfg.enable_imu:
        specs.append((root_frame, cfg.imu_frame, cfg.imu_pose))
    if cfg.enable_fpv_camera:
        specs.append((root_frame, cfg.fpv_frame, cfg.fpv_pose))
        specs.append((cfg.fpv_frame, cfg.fpv_optical_frame, (0.0, 0.0, 0.0, -HALF_PI, 0.0, -HALF_PI)))
    if cfg.enable_tpv_camera:
        specs.append((root_frame, cfg.tpv_frame, cfg.tpv_pose))
    return specs


def get_sensor_bridge_topics(config: Optional[SensorConfig] = None) -> List[str]:
    """Return ros_gz_bridge parameter_bridge arguments for enabled sensors."""
    cfg = config or SensorConfig()
    topics: List[str] = []
    if cfg.enable_lidar:
        topics.append(f"{cfg.lidar_topic}@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan")
        if cfg.enable_3d_lidar:
            topics.append(f"{cfg.lidar_3d_points_topic}@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked")
    if cfg.enable_imu:
        topics.append(f"{cfg.imu_topic}@sensor_msgs/msg/Imu[ignition.msgs.IMU")
    if cfg.enable_fpv_camera:
        topics.append(f"{cfg.fpv_info_topic}@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo")
        if cfg.enable_fpv_rgbd:
            topics.append(f"{cfg.fpv_points_topic}@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked")
    if cfg.enable_tpv_camera:
        topics.append(f"{cfg.tpv_info_topic}@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo")
    return topics


def get_camera_image_topics(config: Optional[SensorConfig] = None) -> List[str]:
    """Return ros_gz_image image_bridge topic names for enabled cameras (RGB + depth)."""
    cfg = config or SensorConfig()
    topics: List[str] = []
    if cfg.enable_fpv_camera:
        topics.append(cfg.fpv_image_topic)
        if cfg.enable_fpv_rgbd:
            topics.append(cfg.fpv_depth_topic)
    if cfg.enable_tpv_camera:
        topics.append(cfg.tpv_image_topic)
    return topics
```

<a id="file-script-gazebo-trajectory-tracer-py"></a>

#### trajectory\_tracer.py

`script/Gazebo/trajectory_tracer.py`

```python
#!/usr/bin/env python3
import math

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class TrajectoryTracer(Node):
    def __init__(self) -> None:
        super().__init__("trajectory_tracer")
        self.declare_parameter("min_distance", 0.05)
        self.declare_parameter("max_points", 1500)

        self.min_dist = float(self.get_parameter("min_distance").value)
        self.max_points = int(self.get_parameter("max_points").value)
        self._last_xy = None

        self.path_pub = self.create_publisher(Path, "/trajectory", qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.odom_cb, qos_profile_sensor_data)
        self.path = Path()
        self.path.header.frame_id = "odom"

    def odom_cb(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self._last_xy is not None:
            if math.hypot(x - self._last_xy[0], y - self._last_xy[1]) < self.min_dist:
                return
        self._last_xy = (x, y)

        frame_id = msg.header.frame_id or "odom"
        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = frame_id
        pose.pose = msg.pose.pose

        self.path.header.stamp = msg.header.stamp
        self.path.header.frame_id = frame_id
        self.path.poses.append(pose)
        if len(self.path.poses) > self.max_points:
            self.path.poses.pop(0)
        self.path_pub.publish(self.path)


def main() -> None:
    rclpy.init()
    node = TrajectoryTracer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

### Rviz/

<a id="file-script-rviz-init-py"></a>

#### \_\_init\_\_.py

`script/Rviz/__init__.py`

```python
"""RViz2 visualization, DDMR model, camera viewer, and Blender-style recorder modules."""

from . import DDMR
from . import rviz
from . import camera
from . import recorder

__all__ = [
    "DDMR",
    "rviz",
    "camera",
    "recorder",
]
```

<a id="file-script-rviz-camera-py"></a>

#### camera.py

`script/Rviz/camera.py`

```python
#!/usr/bin/env python3
"""Triple-POV OpenCV camera viewer for DDMR (1: FPV | 2: TPV | 3: TOP | 4: Split | Q: Quit)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

WINDOW_TITLE = "DDMR Cameras (1: FPV | 2: TPV | 3: TOP | 4: Split | Q: Quit)"


def _ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if msg.encoding not in ("rgb8", "bgr8"):
        return None
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img.copy()


def _placeholder(label: str, width: int = 480, height: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        canvas,
        f"Waiting for {label}...",
        (30, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _overlay_label(frame: np.ndarray, label: str) -> np.ndarray:
    out = frame.copy()
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(out, (10, 10), (34 + tw, 42), (20, 20, 20), -1)
    cv2.putText(
        out,
        label,
        (22, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return out


def _resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == target_h:
        return frame
    new_w = max(1, int(round(w * (target_h / float(h)))))
    return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)


class TripleCameraViewer(Node):
    """Stores latest FPV, TPV, and Top-Down frames for smooth main-thread rendering."""

    def __init__(self) -> None:
        super().__init__("ddmr_camera_viewer")
        self.fpv: Optional[np.ndarray] = None
        self.tpv: Optional[np.ndarray] = None
        self.top: Optional[np.ndarray] = None
        self.mode: int = 4  # 1 = FPV, 2 = TPV, 3 = TOP, 4 = 3-Way Split

        self.create_subscription(Image, "/camera_fpv/image", self._fpv_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_tpv/image", self._tpv_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_top/image", self._top_cb, qos_profile_sensor_data)

    def _fpv_cb(self, msg: Image) -> None:
        self.fpv = _ros_image_to_bgr(msg)

    def _tpv_cb(self, msg: Image) -> None:
        self.tpv = _ros_image_to_bgr(msg)

    def _top_cb(self, msg: Image) -> None:
        self.top = _ros_image_to_bgr(msg)


def main() -> None:
    rclpy.init()
    node = TripleCameraViewer()

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, 1320, 360)

    # Track whether the window has actually been mapped by KDE/X11 before checking close events
    window_seen = False

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)

            fpv_raw = node.fpv if node.fpv is not None else _placeholder("FPV", 480, 360)
            tpv_raw = node.tpv if node.tpv is not None else _placeholder("TPV", 480, 360)
            top_raw = node.top if node.top is not None else _placeholder("TOP", 360, 360)

            if node.mode == 1:
                display = _overlay_label(fpv_raw, "FPV")
            elif node.mode == 2:
                display = _overlay_label(tpv_raw, "TPV")
            elif node.mode == 3:
                display = _overlay_label(top_raw, "TOP")
            else:
                target_h = fpv_raw.shape[0]
                fpv_panel = _overlay_label(_resize_to_height(fpv_raw, target_h), "FPV")
                tpv_panel = _overlay_label(_resize_to_height(tpv_raw, target_h), "TPV")
                top_panel = _overlay_label(_resize_to_height(top_raw, target_h), "TOP")
                display = np.hstack((fpv_panel, tpv_panel, top_panel))

            cv2.imshow(WINDOW_TITLE, display)
            key = cv2.waitKey(15) & 0xFF
            if key == ord("1"):
                node.mode = 1
            elif key == ord("2"):
                node.mode = 2
            elif key == ord("3"):
                node.mode = 3
            elif key == ord("4"):
                node.mode = 4
            elif key in (ord("q"), ord("Q"), 27):
                break

            visible = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                window_seen = True
            elif window_seen and visible < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
```

<a id="file-script-rviz-ddmr-py"></a>

#### DDMR.py

`script/Rviz/DDMR.py`

```python
#!/usr/bin/env python3
"""Reusable TurtleBot3-Burger-class DDMR SDF builder for Ignition Gazebo 6 + ROS 2 Humble."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from script.Gazebo import sensor

MESH_SCALE_MM = "0.001 0.001 0.001"
HALF_PI = math.pi / 2.0


@dataclass(frozen=True)
class DDMRConfig:
    """Kinematic, physical, and ROS 2 topic configuration for the DDMR platform."""

    model_name: str = "ddmr_burger"
    base_footprint_frame: str = "base_footprint"
    base_link_frame: str = "base_link"
    odom_frame: str = "odom"

    # TurtleBot3 Burger geometry (meters)
    base_height_offset: float = 0.010
    wheel_separation: float = 0.160
    wheel_radius: float = 0.033
    wheel_width: float = 0.018
    caster_x: float = -0.081
    caster_radius: float = 0.005

    # Safe spawn clearance so tires settle gently on the ground plane
    spawn_z: float = 0.015

    # DiffDrive limits and rates
    max_linear_accel: float = 1.0
    max_angular_accel: float = 2.0
    odom_publish_frequency: int = 30

    # ROS 2 / Ignition Gazebo topics
    cmd_vel_topic: str = "/cmd_vel"
    odom_topic: str = "/odom"
    tf_topic: str = "/tf"
    joint_state_topic: str = "/joint_states"


def _add_material(visual_el: ET.Element, ambient: str, diffuse: str, specular: str = "0.15 0.15 0.15 1") -> None:
    mat = ET.SubElement(visual_el, "material")
    ET.SubElement(mat, "ambient").text = ambient
    ET.SubElement(mat, "diffuse").text = diffuse
    ET.SubElement(mat, "specular").text = specular
    ET.SubElement(mat, "emissive").text = "0 0 0 1"


def _add_friction(collision_el: ET.Element, mu: float, mu2: float) -> None:
    surface = ET.SubElement(collision_el, "surface")
    friction = ET.SubElement(surface, "friction")
    ode = ET.SubElement(friction, "ode")
    ET.SubElement(ode, "mu").text = f"{mu:.4f}"
    ET.SubElement(ode, "mu2").text = f"{mu2:.4f}"


def _add_wheel(
    model_el: ET.Element,
    side: str,
    y_offset: float,
    wheel_mesh_path: Path,
    cfg: DDMRConfig,
) -> None:
    link_name = f"wheel_{side}_link"
    joint_name = f"wheel_{side}_joint"

    # Link rotated -pi/2 around X so local +Z aligns with model +Y (forward roll axis)
    link = ET.SubElement(model_el, "link", name=link_name)
    ET.SubElement(link, "pose").text = f"0.0 {y_offset:.4f} {cfg.wheel_radius:.4f} {-HALF_PI:.7f} 0 0"

    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass").text = "0.02849894"
    inertia = ET.SubElement(inertial, "inertia")
    ET.SubElement(inertia, "ixx").text = "1.117558e-05"
    ET.SubElement(inertia, "ixy").text = "0"
    ET.SubElement(inertia, "ixz").text = "0"
    ET.SubElement(inertia, "iyy").text = "1.119241e-05"
    ET.SubElement(inertia, "iyz").text = "0"
    ET.SubElement(inertia, "izz").text = "2.071256e-05"

    visual = ET.SubElement(link, "visual", name=f"{link_name}_visual")
    # Counter-rotate +pi/2 around X to match official TurtleBot3 STL orientation
    ET.SubElement(visual, "pose").text = f"0 0 0 {HALF_PI:.7f} 0 0"
    v_geom = ET.SubElement(visual, "geometry")
    if wheel_mesh_path.exists():
        mesh = ET.SubElement(v_geom, "mesh")
        ET.SubElement(mesh, "uri").text = wheel_mesh_path.resolve().as_uri()
        ET.SubElement(mesh, "scale").text = MESH_SCALE_MM
    else:
        cyl = ET.SubElement(v_geom, "cylinder")
        ET.SubElement(cyl, "radius").text = f"{cfg.wheel_radius:.4f}"
        ET.SubElement(cyl, "length").text = f"{cfg.wheel_width:.4f}"
    _add_material(visual, ambient="0.10 0.10 0.10 1", diffuse="0.14 0.14 0.14 1")

    collision = ET.SubElement(link, "collision", name=f"{link_name}_collision")
    ET.SubElement(collision, "pose").text = "0 0 0 0 0 0"
    c_geom = ET.SubElement(collision, "geometry")
    c_cyl = ET.SubElement(c_geom, "cylinder")
    ET.SubElement(c_cyl, "radius").text = f"{cfg.wheel_radius:.4f}"
    ET.SubElement(c_cyl, "length").text = f"{cfg.wheel_width:.4f}"
    _add_friction(collision, mu=1.2, mu2=1.2)

    joint = ET.SubElement(model_el, "joint", name=joint_name, type="revolute")
    ET.SubElement(joint, "parent").text = cfg.base_link_frame
    ET.SubElement(joint, "child").text = link_name
    axis = ET.SubElement(joint, "axis")
    ET.SubElement(axis, "xyz").text = "0 0 1"
    limit = ET.SubElement(axis, "limit")
    ET.SubElement(limit, "lower").text = "-1e16"
    ET.SubElement(limit, "upper").text = "1e16"
    dynamics = ET.SubElement(axis, "dynamics")
    ET.SubElement(dynamics, "damping").text = "0.01"


def build_ddmr_sdf(
    base_dir: Path,
    model_name: str = "ddmr_burger",
    config: Optional[DDMRConfig] = None,
    sensor_config: Optional[sensor.SensorConfig] = None,
) -> str:
    """Build complete, DART-stable SDF 1.9 XML string for the DDMR + sensor suite."""
    cfg = config or DDMRConfig(model_name=model_name)
    if config is not None and model_name != config.model_name:
        cfg = DDMRConfig(**{**config.__dict__, "model_name": model_name})

    base_path = Path(base_dir).resolve()
    meshes_dir = base_path / "meshes"

    sdf = ET.Element("sdf", version="1.9")
    model = ET.SubElement(sdf, "model", name=cfg.model_name)
    ET.SubElement(model, "static").text = "false"
    ET.SubElement(model, "self_collide").text = "false"

    # 1. Canonical ground-projection link: base_footprint
    footprint = ET.SubElement(model, "link", name=cfg.base_footprint_frame)
    ET.SubElement(footprint, "pose").text = "0 0 0 0 0 0"
    fp_inertial = ET.SubElement(footprint, "inertial")
    ET.SubElement(fp_inertial, "mass").text = "0.001"
    fp_inertia = ET.SubElement(fp_inertial, "inertia")
    for tag in ("ixx", "iyy", "izz"):
        ET.SubElement(fp_inertia, tag).text = "1e-6"
    for tag in ("ixy", "ixz", "iyz"):
        ET.SubElement(fp_inertia, tag).text = "0"

    # 2. Chassis link: base_link
    base_link = ET.SubElement(model, "link", name=cfg.base_link_frame)
    ET.SubElement(base_link, "pose").text = f"0 0 {cfg.base_height_offset:.4f} 0 0 0"

    base_inertial = ET.SubElement(base_link, "inertial")
    # COM centered in chassis so robot rests gently on drive wheels + rear caster
    ET.SubElement(base_inertial, "pose").text = "-0.032 0 0.070 0 0 0"
    ET.SubElement(base_inertial, "mass").text = "0.82573504"
    base_inertia = ET.SubElement(base_inertial, "inertia")
    ET.SubElement(base_inertia, "ixx").text = "2.2124416e-03"
    ET.SubElement(base_inertia, "ixy").text = "-1.2294101e-05"
    ET.SubElement(base_inertia, "ixz").text = "3.4938785e-05"
    ET.SubElement(base_inertia, "iyy").text = "2.1193702e-03"
    ET.SubElement(base_inertia, "iyz").text = "-5.0120904e-06"
    ET.SubElement(base_inertia, "izz").text = "2.0064271e-03"

    base_mesh_path = meshes_dir / "bases" / "burger_base.stl"
    base_visual = ET.SubElement(base_link, "visual", name="base_visual")
    ET.SubElement(base_visual, "pose").text = "-0.032 0 0 0 0 0"
    bv_geom = ET.SubElement(base_visual, "geometry")
    if base_mesh_path.exists():
        b_mesh = ET.SubElement(bv_geom, "mesh")
        ET.SubElement(b_mesh, "uri").text = base_mesh_path.resolve().as_uri()
        ET.SubElement(b_mesh, "scale").text = MESH_SCALE_MM
    else:
        b_box = ET.SubElement(bv_geom, "box")
        ET.SubElement(b_box, "size").text = "0.140 0.140 0.143"
    _add_material(base_visual, ambient="0.22 0.22 0.25 1", diffuse="0.28 0.28 0.32 1")

    base_collision = ET.SubElement(base_link, "collision", name="base_collision")
    ET.SubElement(base_collision, "pose").text = "-0.032 0 0.070 0 0 0"
    bc_geom = ET.SubElement(base_collision, "geometry")
    bc_box = ET.SubElement(bc_geom, "box")
    ET.SubElement(bc_box, "size").text = "0.140 0.140 0.143"

    base_joint = ET.SubElement(model, "joint", name="base_joint", type="fixed")
    ET.SubElement(base_joint, "parent").text = cfg.base_footprint_frame
    ET.SubElement(base_joint, "child").text = cfg.base_link_frame

    # 3. Left and Right drive wheels
    half_sep = cfg.wheel_separation / 2.0
    _add_wheel(model, "left", +half_sep, meshes_dir / "wheels" / "left_tire.stl", cfg)
    _add_wheel(model, "right", -half_sep, meshes_dir / "wheels" / "right_tire.stl", cfg)

    # 4. Low-friction rear ball caster (prevents pitching and floor snagging)
    caster = ET.SubElement(model, "link", name="caster_back_link")
    ET.SubElement(caster, "pose").text = f"{cfg.caster_x:.4f} 0 {cfg.caster_radius:.4f} 0 0 0"
    c_inertial = ET.SubElement(caster, "inertial")
    ET.SubElement(c_inertial, "mass").text = "0.005"
    c_inertia = ET.SubElement(c_inertial, "inertia")
    for tag in ("ixx", "iyy", "izz"):
        ET.SubElement(c_inertia, tag).text = "1e-5"
    for tag in ("ixy", "ixz", "iyz"):
        ET.SubElement(c_inertia, tag).text = "0"

    c_vis = ET.SubElement(caster, "visual", name="caster_back_visual")
    cv_geom = ET.SubElement(c_vis, "geometry")
    cv_sph = ET.SubElement(cv_geom, "sphere")
    ET.SubElement(cv_sph, "radius").text = f"{cfg.caster_radius:.4f}"
    _add_material(c_vis, ambient="0.35 0.35 0.38 1", diffuse="0.45 0.45 0.50 1")

    c_col = ET.SubElement(caster, "collision", name="caster_back_collision")
    cc_geom = ET.SubElement(c_col, "geometry")
    cc_sph = ET.SubElement(cc_geom, "sphere")
    ET.SubElement(cc_sph, "radius").text = f"{cfg.caster_radius:.4f}"
    _add_friction(c_col, mu=0.001, mu2=0.001)

    caster_joint = ET.SubElement(model, "joint", name="caster_back_joint", type="fixed")
    ET.SubElement(caster_joint, "parent").text = cfg.base_link_frame
    ET.SubElement(caster_joint, "child").text = "caster_back_link"

    # 5. Attach specialized sensor suite (LiDAR, FPV/TPV cameras, IMU)
    sensor.attach_all_sensors(
        model,
        base_dir=base_path,
        parent_link=cfg.base_link_frame,
        config=sensor_config,
    )

    # 6. Ignition Gazebo 6 Differential Drive plugin
    diff_drive = ET.SubElement(
        model,
        "plugin",
        filename="ignition-gazebo-diff-drive-system",
        name="ignition::gazebo::systems::DiffDrive",
    )
    ET.SubElement(diff_drive, "left_joint").text = "wheel_left_joint"
    ET.SubElement(diff_drive, "right_joint").text = "wheel_right_joint"
    ET.SubElement(diff_drive, "wheel_separation").text = f"{cfg.wheel_separation:.4f}"
    ET.SubElement(diff_drive, "wheel_radius").text = f"{cfg.wheel_radius:.4f}"
    ET.SubElement(diff_drive, "odom_publish_frequency").text = str(cfg.odom_publish_frequency)
    ET.SubElement(diff_drive, "max_linear_acceleration").text = f"{cfg.max_linear_accel:.2f}"
    ET.SubElement(diff_drive, "min_linear_acceleration").text = f"{-cfg.max_linear_accel:.2f}"
    ET.SubElement(diff_drive, "max_angular_acceleration").text = f"{cfg.max_angular_accel:.2f}"
    ET.SubElement(diff_drive, "min_angular_acceleration").text = f"{-cfg.max_angular_accel:.2f}"
    ET.SubElement(diff_drive, "topic").text = cfg.cmd_vel_topic
    ET.SubElement(diff_drive, "odom_topic").text = "/wheel_odom_raw"
    ET.SubElement(diff_drive, "tf_topic").text = "/wheel_tf_raw"
    ET.SubElement(diff_drive, "frame_id").text = cfg.odom_frame
    ET.SubElement(diff_drive, "child_frame_id").text = cfg.base_footprint_frame

    odom_pub = ET.SubElement(
        model,
        "plugin",
        filename="ignition-gazebo-odometry-publisher-system",
        name="ignition::gazebo::systems::OdometryPublisher",
    )
    ET.SubElement(odom_pub, "odom_frame").text = cfg.odom_frame
    ET.SubElement(odom_pub, "robot_base_frame").text = cfg.base_footprint_frame
    ET.SubElement(odom_pub, "odom_publish_frequency").text = str(cfg.odom_publish_frequency)
    ET.SubElement(odom_pub, "odom_topic").text = cfg.odom_topic
    ET.SubElement(odom_pub, "tf_topic").text = cfg.tf_topic
    ET.SubElement(odom_pub, "dimensions").text = "2"

    # 7. Joint State Publisher plugin (for RViz / wheel telemetry)
    jsp = ET.SubElement(
        model,
        "plugin",
        filename="ignition-gazebo-joint-state-publisher-system",
        name="ignition::gazebo::systems::JointStatePublisher",
    )
    ET.SubElement(jsp, "topic").text = cfg.joint_state_topic
    ET.SubElement(jsp, "joint_name").text = "wheel_left_joint"
    ET.SubElement(jsp, "joint_name").text = "wheel_right_joint"

    ET.indent(sdf, space="  ")
    return ET.tostring(sdf, encoding="unicode", xml_declaration=True)


def get_robot_bridge_topics(
    config: Optional[DDMRConfig] = None,
    sensor_config: Optional[sensor.SensorConfig] = None,
) -> List[str]:
    """Return all ros_gz_bridge topics required by the DDMR platform and its sensors."""
    cfg = config or DDMRConfig()
    core_topics = [
        "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
        f"{cfg.cmd_vel_topic}@geometry_msgs/msg/Twist]ignition.msgs.Twist",
        f"{cfg.odom_topic}@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
        f"{cfg.tf_topic}@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V",
        f"{cfg.joint_state_topic}@sensor_msgs/msg/JointState[ignition.msgs.Model",
    ]
    return core_topics + sensor.get_sensor_bridge_topics(sensor_config)


def get_camera_image_topics(sensor_config: Optional[sensor.SensorConfig] = None) -> List[str]:
    """Return image_bridge topics for all enabled DDMR cameras."""
    return sensor.get_camera_image_topics(sensor_config)


def get_static_tf_specs(
    config: Optional[DDMRConfig] = None,
    sensor_config: Optional[sensor.SensorConfig] = None,
) -> List[Tuple[str, str, Tuple[float, float, float, float, float, float]]]:
    """Return all static TF specs (base_link + all sensors) relative to base_footprint."""
    cfg = config or DDMRConfig()
    specs: List[Tuple[str, str, Tuple[float, float, float, float, float, float]]] = [
        (cfg.base_footprint_frame, cfg.base_link_frame, (0.0, 0.0, cfg.base_height_offset, 0.0, 0.0, 0.0)),
    ]
    specs.extend(sensor.get_static_tf_specs(sensor_config, root_frame=cfg.base_footprint_frame))
    return specs

def build_ddmr_urdf(
    base_dir: Path,
    config: Optional[DDMRConfig] = None,
    sensor_config: Optional[sensor.SensorConfig] = None,
) -> str:
    """Build matching URDF XML string for robot_state_publisher & RViz2 RobotModel."""
    cfg = config or DDMRConfig()
    scfg = sensor_config or sensor.SensorConfig()
    meshes_dir = Path(base_dir).resolve() / "meshes"

    robot = ET.Element("robot", name=cfg.model_name)

    def _add_mat(name: str, rgba: str) -> None:
        m = ET.SubElement(robot, "material", name=name)
        ET.SubElement(m, "color", rgba=rgba)

    _add_mat("dark_grey", "0.24 0.24 0.28 1.0")
    _add_mat("tire_black", "0.10 0.10 0.10 1.0")
    _add_mat("lidar_slate", "0.18 0.20 0.24 1.0")
    _add_mat("cam_blue", "0.15 0.45 0.85 1.0")

    # 1. base_footprint -> base_link
    ET.SubElement(robot, "link", name=cfg.base_footprint_frame)

    base_link = ET.SubElement(robot, "link", name=cfg.base_link_frame)
    bv = ET.SubElement(base_link, "visual")
    ET.SubElement(bv, "origin", xyz="-0.032 0 0", rpy="0 0 0")
    bgeom = ET.SubElement(bv, "geometry")
    base_stl = meshes_dir / "bases" / "burger_base.stl"
    if base_stl.exists():
        ET.SubElement(bgeom, "mesh", filename=base_stl.resolve().as_uri(), scale=MESH_SCALE_MM)
    else:
        ET.SubElement(bgeom, "box", size="0.140 0.140 0.143")
    ET.SubElement(bv, "material", name="dark_grey")

    bj = ET.SubElement(robot, "joint", name="base_joint", type="fixed")
    ET.SubElement(bj, "parent", link=cfg.base_footprint_frame)
    ET.SubElement(bj, "child", link=cfg.base_link_frame)
    ET.SubElement(bj, "origin", xyz=f"0 0 {cfg.base_height_offset:.4f}", rpy="0 0 0")

    # 2. Left & Right drive wheels (revolute joints matching Gazebo /joint_states)
    half_sep = cfg.wheel_separation / 2.0
    wheel_z_rel = cfg.wheel_radius - cfg.base_height_offset
    for side, y_off, stl_name in (
        ("left", half_sep, "left_tire.stl"),
        ("right", -half_sep, "right_tire.stl"),
    ):
        w_link = ET.SubElement(robot, "link", name=f"wheel_{side}_link")
        wv = ET.SubElement(w_link, "visual")
        ET.SubElement(wv, "origin", xyz="0 0 0", rpy=f"{HALF_PI:.7f} 0 0")
        wgeom = ET.SubElement(wv, "geometry")
        w_stl = meshes_dir / "wheels" / stl_name
        if w_stl.exists():
            ET.SubElement(wgeom, "mesh", filename=w_stl.resolve().as_uri(), scale=MESH_SCALE_MM)
        else:
            ET.SubElement(wgeom, "cylinder", radius=f"{cfg.wheel_radius:.4f}", length=f"{cfg.wheel_width:.4f}")
        ET.SubElement(wv, "material", name="tire_black")

        wj = ET.SubElement(robot, "joint", name=f"wheel_{side}_joint", type="continuous")
        ET.SubElement(wj, "parent", link=cfg.base_link_frame)
        ET.SubElement(wj, "child", link=f"wheel_{side}_link")
        ET.SubElement(wj, "origin", xyz=f"0 {y_off:.4f} {wheel_z_rel:.4f}", rpy=f"{-HALF_PI:.7f} 0 0")
        ET.SubElement(wj, "axis", xyz="0 0 1")

    # 3. Sensor links (exact poses from SensorConfig relative to base_footprint)
    def _add_fixed_sensor_link(
        parent: str,
        child: str,
        joint_name: str,
        pose: Tuple[float, float, float, float, float, float],
        visual_kind: Optional[str] = None,
    ) -> None:
        lnk = ET.SubElement(robot, "link", name=child)
        if visual_kind == "lds":
            vis = ET.SubElement(lnk, "visual")
            ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
            g = ET.SubElement(vis, "geometry")
            lds_stl = meshes_dir / "sensors" / "lds.stl"
            if lds_stl.exists():
                ET.SubElement(g, "mesh", filename=lds_stl.resolve().as_uri(), scale=MESH_SCALE_MM)
            else:
                ET.SubElement(g, "cylinder", radius="0.035", length="0.0315")
            ET.SubElement(vis, "material", name="lidar_slate")
        elif visual_kind == "cam":
            vis = ET.SubElement(lnk, "visual")
            ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
            g = ET.SubElement(vis, "geometry")
            ET.SubElement(g, "box", size="0.020 0.045 0.020")
            ET.SubElement(vis, "material", name="cam_blue")

        j = ET.SubElement(robot, "joint", name=joint_name, type="fixed")
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=child)
        x, y, z, r, p, yw = pose
        ET.SubElement(j, "origin", xyz=f"{x:.6f} {y:.6f} {z:.6f}", rpy=f"{r:.6f} {p:.6f} {yw:.6f}")

    if scfg.enable_lidar:
        _add_fixed_sensor_link(cfg.base_footprint_frame, scfg.lidar_frame, "lds_joint", scfg.lidar_pose, "lds")
    if scfg.enable_imu:
        _add_fixed_sensor_link(cfg.base_footprint_frame, scfg.imu_frame, "imu_joint", scfg.imu_pose)
    if scfg.enable_fpv_camera:
        _add_fixed_sensor_link(cfg.base_footprint_frame, scfg.fpv_frame, "camera_fpv_joint", scfg.fpv_pose, "cam")
        _add_fixed_sensor_link(
            scfg.fpv_frame,
            scfg.fpv_optical_frame,
            "camera_fpv_optical_joint",
            (0.0, 0.0, 0.0, -HALF_PI, 0.0, -HALF_PI),
        )
    if scfg.enable_tpv_camera:
        _add_fixed_sensor_link(cfg.base_footprint_frame, scfg.tpv_frame, "camera_tpv_joint", scfg.tpv_pose)

    ET.indent(robot, space="  ")
    return ET.tostring(robot, encoding="unicode")
```

<a id="file-script-rviz-recorder-py"></a>

#### recorder.py

`script/Rviz/recorder.py`

```python
#!/usr/bin/env python3
"""Blender-style RViz2 bag recorder, interactive offline replayer, and NVENC MP4 capturer."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from script import optimize

RECORDINGS_DIR = BASE_DIR / "recordings"

RVIZ_BAG_TOPICS: List[str] = [
    "/clock",
    "/tf",
    "/tf_static",
    "/joint_states",
    "/robot_description",
    "/scan",
    "/scan/points",
    "/odom",
    "/trajectory",
    "/imu",
    "/camera_fpv/image",
    "/camera_fpv/camera_info",
]


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _find_rviz_window_geometry(timeout_sec: float = 20.0) -> Optional[Tuple[int, int, int, int]]:
    """Locate the RViz2 X11 window and return (x, y, width, height) with even dimensions."""
    if not shutil.which("xdotool") or not shutil.which("xwininfo"):
        print("[recorder] Missing 'xdotool' or 'xwininfo'. Install with: sudo apt install -y xdotool x11-utils")
        return None

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        res = subprocess.run(
            ["xdotool", "search", "--name", "RViz"],
            capture_output=True,
            text=True,
            check=False,
        )
        win_ids = [w.strip() for w in res.stdout.splitlines() if w.strip()]
        for wid in reversed(win_ids):
            info = subprocess.run(
                ["xwininfo", "-id", wid],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            mx = re.search(r"Absolute upper-left X:\s+(-?\d+)", info)
            my = re.search(r"Absolute upper-left Y:\s+(-?\d+)", info)
            mw = re.search(r"Width:\s+(\d+)", info)
            mh = re.search(r"Height:\s+(\d+)", info)
            if mx and my and mw and mh:
                x, y = max(0, int(mx.group(1))), max(0, int(my.group(1)))
                w, h = int(mw.group(1)), int(mh.group(1))
                # H.264 requires even width/height
                w -= w % 2
                h -= h % 2
                if w >= 200 and h >= 200:
                    return (x, y, w, h)
        time.sleep(0.5)

    print("[recorder] Timed out waiting for RViz2 window.")
    return None


def _has_nvenc() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "h264_nvenc" in res.stdout


def start_bag_recording(output_dir: Optional[Path] = None) -> subprocess.Popen:
    """Start ros2 bag record for all RViz2 3D replay topics."""
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    bag_path = output_dir or (RECORDINGS_DIR / f"bag_{_timestamp()}")
    cmd = ["ros2", "bag", "record", "-o", str(bag_path), *RVIZ_BAG_TOPICS]
    print(f"[recorder] Recording ROS 2 bag -> {bag_path}")
    return subprocess.Popen(cmd)


def start_rviz_mp4_capture(
    output_mp4: Optional[Path] = None,
    fps: int = 30,
) -> Optional[subprocess.Popen]:
    """Capture the live RViz2 window to MP4 using RTX 3050 NVENC (or libx264 fallback)."""
    if not shutil.which("ffmpeg"):
        print("[recorder] Missing 'ffmpeg'. Install with: sudo apt install -y ffmpeg")
        return None

    geom = _find_rviz_window_geometry()
    if geom is None:
        return None

    x, y, w, h = geom
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = output_mp4 or (RECORDINGS_DIR / f"rviz_{_timestamp()}.mp4")
    display = os.environ.get("DISPLAY", ":0")

    encoder_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
        if _has_nvenc()
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "x11grab",
        "-framerate", str(fps),
        "-video_size", f"{w}x{h}",
        "-i", f"{display}+{x},{y}",
        *encoder_args,
        "-pix_fmt", "yuv420p",
        str(mp4_path),
    ]
    print(f"[recorder] Capturing RViz2 ({w}x{h} @ {fps}fps) -> {mp4_path}")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _stop_proc(proc: Optional[subprocess.Popen], send_q: bool = False) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if send_q and proc.stdin is not None:
            proc.stdin.write(b"q")
            proc.stdin.flush()
            proc.wait(timeout=5.0)
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        proc.terminate()


def run_interactive_replay(
    bag_dir: Path,
    mode: str = "3d",
    rate: float = 1.0,
    record_mp4: bool = False,
    fps: int = 30,
    profile_name: str = "balanced",
) -> int:
    """Blender-style offline replay: RViz2 + ros2 bag play (no Gazebo), 100% interactive camera."""
    if not bag_dir.exists():
        print(f"[recorder] Bag directory not found: {bag_dir}")
        return 1

    prof = optimize.get_profile(profile_name)
    env = os.environ.copy()
    env.update(optimize.get_gpu_env(prof))

    rviz_dir = BASE_DIR / "script" / "Rviz"
    if mode == "top_lidar":
        cfg_path = optimize.write_lidar_topdown_rviz_config(rviz_dir / "misi6_lidar_top.rviz", prof)
    else:
        cfg_path = optimize.write_optimized_rviz_config(rviz_dir / "misi6.rviz", prof)

    rviz_proc = subprocess.Popen(
        [
            "ros2", "run", "rviz2", "rviz2",
            "-d", str(cfg_path),
            "--ros-args", "-p", "use_sim_time:=true",
        ],
        env=env,
    )
    time.sleep(2.5)

    mp4_proc = start_rviz_mp4_capture(fps=fps) if record_mp4 else None

    print(f"[recorder] Playing bag '{bag_dir}' at {rate}x in '{mode}' mode (Space = Pause, Ctrl+C = Stop)")
    bag_proc = subprocess.Popen(
        ["ros2", "bag", "play", str(bag_dir), "--clock", "--rate", str(rate)]
    )

    try:
        bag_proc.wait()
        print("[recorder] Bag playback finished. Close RViz2 or press Ctrl+C to exit.")
        if mp4_proc is not None:
            _stop_proc(mp4_proc, send_q=True)
            mp4_proc = None
        rviz_proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        _stop_proc(mp4_proc, send_q=True)
        _stop_proc(bag_proc)
        _stop_proc(rviz_proc)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Blender-style RViz2 recorder & interactive replayer")
    parser.add_argument("--record-bag", action="store_true", help="Record ROS 2 bag of active simulation")
    parser.add_argument("--record-mp4", action="store_true", help="Capture RViz2 window to MP4 video")
    parser.add_argument("--replay", type=Path, default=None, help="Replay a saved bag in RViz2 (no Gazebo)")
    parser.add_argument("--mode", choices=("3d", "top_lidar"), default="3d", help="RViz2 interactive mode")
    parser.add_argument("--rate", type=float, default=1.0, help="Replay speed multiplier (e.g. 0.5, 1.0, 2.0)")
    parser.add_argument("--fps", type=int, default=30, help="MP4 capture framerate")
    parser.add_argument("--profile", choices=tuple(optimize.PROFILES.keys()), default="balanced")
    args = parser.parse_args()

    if args.replay is not None:
        return run_interactive_replay(
            bag_dir=args.replay,
            mode=args.mode,
            rate=args.rate,
            record_mp4=args.record_mp4,
            fps=args.fps,
            profile_name=args.profile,
        )

    bag_proc = start_bag_recording() if args.record_bag else None
    mp4_proc = start_rviz_mp4_capture(fps=args.fps) if args.record_mp4 else None

    if bag_proc is None and mp4_proc is None:
        parser.print_help()
        return 0

    try:
        while True:
            time.sleep(0.5)
            if bag_proc is not None and bag_proc.poll() is not None:
                break
            if mp4_proc is not None and mp4_proc.poll() is not None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        _stop_proc(mp4_proc, send_q=True)
        _stop_proc(bag_proc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

<a id="file-script-rviz-rviz-py"></a>

#### rviz.py

`script/Rviz/rviz.py`

```python
#!/usr/bin/env python3
"""RViz2 launcher helper supporting interactive 3D and Top-Down LiDAR-only modes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from launch_ros.actions import Node
from script import optimize

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RVIZ_CONFIG = BASE_DIR / "misi6.rviz"
LIDAR_TOP_RVIZ_CONFIG = BASE_DIR / "misi6_lidar_top.rviz"


def ensure_rviz_config(
    config_path: Optional[Path] = None,
    profile: Optional[optimize.OptimizationProfile] = None,
    mode: str = "3d",
) -> Path:
    """Ensure the requested RViz2 preset exists without overwriting saved user layouts."""
    prof = profile or optimize.get_profile("balanced")
    if mode == "top_lidar":
        return optimize.write_lidar_topdown_rviz_config(config_path or LIDAR_TOP_RVIZ_CONFIG, prof)
    return optimize.write_optimized_rviz_config(config_path or DEFAULT_RVIZ_CONFIG, prof)


def create_rviz_node(
    config_path: Optional[Path] = None,
    profile: Optional[optimize.OptimizationProfile] = None,
    mode: str = "3d",
) -> Node:
    """Return a ROS 2 launch Node for RViz2 using sim time and NVIDIA PRIME offload."""
    prof = profile or optimize.get_profile("balanced")
    cfg = ensure_rviz_config(config_path=config_path, profile=prof, mode=mode)
    return Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", str(cfg)],
        parameters=[{"use_sim_time": True}],
        additional_env=optimize.get_gpu_env(prof),
        output="screen",
    )
```

<a id="file-script-init-py"></a>

### \_\_init\_\_.py

`script/__init__.py`

```python
"""Top-level package hub for Misi6 ROS 2 simulation scripts."""

from . import optimize
from .Gazebo import ball_spawner, maze_to_gazebo, sensor, trajectory_tracer
from .Rviz import DDMR, camera, rviz
from .Controller import control

__all__ = [
    "optimize",
    "ball_spawner",
    "maze_to_gazebo",
    "sensor",
    "trajectory_tracer",
    "DDMR",
    "camera",
    "rviz",
    "control",
]
```

<a id="file-script-optimize-py"></a>

### optimize.py

`script/optimize.py`

```python
#!/usr/bin/env python3
"""Shared Gazebo + RViz2 optimizer, NVIDIA PRIME offload, 286-wall cache, and MOGI-ROS RViz layout."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE_DIR / ".cache"
CACHE_META_FILE = CACHE_DIR / "maze_cache.json"

OVERHEAD_MODEL_NAME = "overhead_camera"
OVERHEAD_FRAME_ID = "camera_top_link"
OVERHEAD_IMAGE_TOPIC = "/camera_top/image"
OVERHEAD_INFO_TOPIC = "/camera_top/camera_info"


@dataclass(frozen=True)
class OptimizationProfile:
    """Unified tuning knobs for Ignition Gazebo 6, RViz2, and ROS 2 nodes."""

    name: str
    use_nvidia_offload: bool = True
    headless_gazebo: bool = False
    enable_shadows: bool = False

    # DART physics tuning
    physics_step_size: float = 0.004
    physics_update_rate: int = 250

    # Cached downscaled brick texture size (keeps all 286 separate walls intact)
    wall_texture_max_px: int = 256

    # 3D LiDAR & RGB-D PointCloud2 settings
    lidar_vertical_samples: int = 16
    lidar_decay_time: float = 25.0
    # 3D LiDAR & RGB-D PointCloud2 settings (MOGI-ROS clean rendering)
    lidar_vertical_samples: int = 32
    lidar_3d_h_samples: int = 640
    lidar_3d_fps: float = 8.0
    lidar_decay_time: float = 12.0
    camera_cloud_decay_time: float = 8.0
    camera_cloud_decay_time: float = 10.0

    # Robot camera settings
    fpv_width: int = 480
    fpv_height: int = 360
    fpv_fps: float = 15.0
    tpv_width: int = 480
    tpv_height: int = 360
    tpv_fps: float = 12.0

    # 3rd Top-Down Maze camera (1:1 aspect ratio, 45 deg HFOV)
    top_width: int = 512
    top_height: int = 512
    top_fps: float = 8.0
    top_fov_rad: float = 0.785398

    # RViz2 & Trajectory optimization
    rviz_fps: int = 15
    trajectory_min_dist: float = 0.05
    trajectory_max_points: int = 1500


PROFILES: Dict[str, OptimizationProfile] = {
    "balanced": OptimizationProfile(name="balanced"),
    "low_ram": OptimizationProfile(
        name="low_ram",
        headless_gazebo=True,
        enable_shadows=False,
        physics_step_size=0.004,
        physics_update_rate=250,
        wall_texture_max_px=128,
        lidar_vertical_samples=8,
        lidar_decay_time=8.0,
        camera_cloud_decay_time=3.0,
        fpv_width=320,
        fpv_height=240,
        fpv_fps=12.0,
        tpv_width=320,
        tpv_height=240,
        tpv_fps=8.0,
        top_width=512,
        top_height=512,
        top_fps=5.0,
        rviz_fps=12,
        trajectory_min_dist=0.08,
        trajectory_max_points=1000,
    ),
    "quality": OptimizationProfile(
        name="quality",
        headless_gazebo=False,
        enable_shadows=True,
        physics_step_size=0.002,
        physics_update_rate=500,
        wall_texture_max_px=512,
        lidar_vertical_samples=24,
        lidar_decay_time=60.0,
        camera_cloud_decay_time=25.0,
        fpv_width=640,
        fpv_height=480,
        fpv_fps=20.0,
        tpv_width=640,
        tpv_height=480,
        tpv_fps=15.0,
        top_width=640,
        top_height=640,
        top_fps=10.0,
        rviz_fps=20,
        trajectory_min_dist=0.04,
        trajectory_max_points=2500,
    ),
}


def get_profile(name: str = "balanced", headless_override: Optional[bool] = None) -> OptimizationProfile:
    """Return a named optimization profile with optional headless override."""
    prof = PROFILES.get(name, PROFILES["balanced"])
    if headless_override is not None and headless_override != prof.headless_gazebo:
        data = asdict(prof)
        data["headless_gazebo"] = headless_override
        return OptimizationProfile(**data)
    return prof


# ---------------------------------------------------------------------------
# 1. NVIDIA PRIME Render Offload (Gazebo OGRE2 + RViz2 OpenGL on RTX 3050)
# ---------------------------------------------------------------------------
def has_nvidia_gpu() -> bool:
    return Path("/dev/nvidia0").exists() or shutil.which("nvidia-smi") is not None


def get_gpu_env(profile: OptimizationProfile) -> Dict[str, str]:
    if not profile.use_nvidia_offload or not has_nvidia_gpu():
        return {}
    return {
        "__NV_PRIME_RENDER_OFFLOAD": "1",
        "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
        "__VK_LAYER_NV_optimus": "NVIDIA_only",
    }


def configure_nvidia_env(profile: OptimizationProfile) -> Dict[str, str]:
    gpu_env = get_gpu_env(profile)
    for k, v in gpu_env.items():
        os.environ[k] = v
    if gpu_env:
        print("[optimize] NVIDIA PRIME offload enabled for Gazebo & RViz2.")
    else:
        print("[optimize] Using default OpenGL renderer.")
    return gpu_env


# ---------------------------------------------------------------------------
# 2. 286-Wall Build Cache & Cached Downscaled Brick Texture
# ---------------------------------------------------------------------------
def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_maze_cache_key(
    maze_image: Path,
    texture_path: Path,
    cell_size: float,
    wall_thickness: float,
    wall_height: float,
    profile: OptimizationProfile,
) -> str:
    payload = {
        "maze_sha": _file_sha256(maze_image),
        "tex_sha": _file_sha256(texture_path),
        "cell_size": cell_size,
        "wall_thickness": wall_thickness,
        "wall_height": wall_height,
        "enable_shadows": profile.enable_shadows,
        "physics_step_size": profile.physics_step_size,
        "physics_update_rate": profile.physics_update_rate,
        "wall_texture_max_px": profile.wall_texture_max_px,
        "top_width": profile.top_width,
        "top_height": profile.top_height,
        "top_fps": profile.top_fps,
        "top_fov_rad": profile.top_fov_rad,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def is_maze_cache_valid(output_sdf: Path, cache_key: str) -> bool:
    if not output_sdf.exists() or not CACHE_META_FILE.exists():
        return False
    try:
        meta = json.loads(CACHE_META_FILE.read_text(encoding="utf-8"))
        return meta.get("cache_key") == cache_key and meta.get("output_sdf") == str(output_sdf.resolve())
    except (OSError, json.JSONDecodeError):
        return False


def save_maze_cache(output_sdf: Path, cache_key: str, rows: int, cols: int, camera_z: float) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "cache_key": cache_key,
        "output_sdf": str(output_sdf.resolve()),
        "rows": rows,
        "cols": cols,
        "camera_z": camera_z,
    }
    CACHE_META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def get_cached_camera_z(default_z: float = 16.80) -> float:
    if not CACHE_META_FILE.exists():
        return default_z
    try:
        meta = json.loads(CACHE_META_FILE.read_text(encoding="utf-8"))
        return float(meta.get("camera_z", default_z))
    except (OSError, json.JSONDecodeError, ValueError):
        return default_z


def prepare_cached_wall_texture(texture_path: Path, max_px: int) -> Optional[str]:
    if not texture_path.exists():
        return None
    if cv2 is None or max_px <= 0:
        return texture_path.resolve().as_uri()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_tex = CACHE_DIR / f"texture_wall_{max_px}.png"

    needs_build = not cached_tex.exists() or cached_tex.stat().st_mtime < texture_path.stat().st_mtime
    if needs_build:
        img = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
        if img is None:
            return texture_path.resolve().as_uri()
        h, w = img.shape[:2]
        if max(h, w) > max_px:
            scale = max_px / float(max(h, w))
            resized = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imwrite(str(cached_tex), resized)
        else:
            shutil.copy2(texture_path, cached_tex)

    return cached_tex.resolve().as_uri()


# ---------------------------------------------------------------------------
# 3. Exact Top-Down Overhead Camera Placement + Gazebo World Optimization
# ---------------------------------------------------------------------------
def compute_overhead_camera_z(
    rows: int,
    cols: int,
    cell_size: float,
    wall_thickness: float,
    wall_height: float,
    hfov_rad: float,
    margin_scale: float = 1.0,
) -> float:
    outer_width = max(rows, cols) * cell_size + wall_thickness
    half_span = (outer_width * margin_scale) / 2.0
    return wall_height + half_span / math.tan(hfov_rad / 2.0)


def inject_overhead_camera_and_optimize_world(
    world_sdf_path: Path,
    rows: int,
    cols: int,
    cell_size: float,
    wall_thickness: float,
    wall_height: float,
    profile: OptimizationProfile,
) -> float:
    tree = ET.parse(world_sdf_path)
    root = tree.getroot()
    world = root.find("world")
    if world is None:
        return 16.80

    physics = world.find("physics")
    if physics is not None:
        step_el = physics.find("max_step_size")
        rate_el = physics.find("real_time_update_rate")
        if step_el is not None:
            step_el.text = f"{profile.physics_step_size:.4f}"
        if rate_el is not None:
            rate_el.text = str(profile.physics_update_rate)

    shadow_str = "true" if profile.enable_shadows else "false"
    scene = world.find("scene")
    if scene is not None:
        sh = scene.find("shadows")
        if sh is None:
            sh = ET.SubElement(scene, "shadows")
        sh.text = shadow_str

    for light in world.findall("light"):
        cs = light.find("cast_shadows")
        if cs is None:
            cs = ET.SubElement(light, "cast_shadows")
        cs.text = shadow_str

    for model in world.findall("model"):
        if model.attrib.get("name") == "maze_walls":
            for vis in model.findall(".//visual"):
                cs = vis.find("cast_shadows")
                if cs is None:
                    cs = ET.SubElement(vis, "cast_shadows")
                cs.text = shadow_str

    for model in list(world.findall("model")):
        if model.attrib.get("name") == OVERHEAD_MODEL_NAME:
            world.remove(model)

    z_cam = compute_overhead_camera_z(
        rows=rows,
        cols=cols,
        cell_size=cell_size,
        wall_thickness=wall_thickness,
        wall_height=wall_height,
        hfov_rad=profile.top_fov_rad,
    )

    cam_model = ET.SubElement(world, "model", name=OVERHEAD_MODEL_NAME)
    ET.SubElement(cam_model, "static").text = "true"
    ET.SubElement(cam_model, "pose").text = f"0.0000 0.0000 {z_cam:.4f} 0.0000 1.5707963 1.5707963"

    cam_link = ET.SubElement(cam_model, "link", name=OVERHEAD_FRAME_ID)
    cam_sensor = ET.SubElement(cam_link, "sensor", name="camera_top", type="camera")
    ET.SubElement(cam_sensor, "pose").text = "0 0 0 0 0 0"
    ET.SubElement(cam_sensor, "topic").text = OVERHEAD_IMAGE_TOPIC
    ET.SubElement(cam_sensor, "update_rate").text = f"{profile.top_fps:.1f}"
    ET.SubElement(cam_sensor, "always_on").text = "true"
    ET.SubElement(cam_sensor, "visualize").text = "false"
    ET.SubElement(cam_sensor, "ignition_frame_id").text = OVERHEAD_FRAME_ID

    cam_el = ET.SubElement(cam_sensor, "camera")
    ET.SubElement(cam_el, "camera_info_topic").text = OVERHEAD_INFO_TOPIC
    ET.SubElement(cam_el, "horizontal_fov").text = f"{profile.top_fov_rad:.6f}"
    img_el = ET.SubElement(cam_el, "image")
    ET.SubElement(img_el, "width").text = str(profile.top_width)
    ET.SubElement(img_el, "height").text = str(profile.top_height)
    ET.SubElement(img_el, "format").text = "R8G8B8"
    clip_el = ET.SubElement(cam_el, "clip")
    ET.SubElement(clip_el, "near").text = "0.2"
    ET.SubElement(clip_el, "far").text = f"{max(40.0, z_cam + 10.0):.1f}"

    ET.indent(root, space="  ")
    tree.write(world_sdf_path, encoding="utf-8", xml_declaration=True)
    return z_cam


# ---------------------------------------------------------------------------
# 4. SensorConfig & MOGI-ROS Style RViz2 Configuration
# ---------------------------------------------------------------------------
def build_sensor_config(profile: OptimizationProfile):
    """Build a 2D + MOGI-ROS 3D LiDAR & RGB-D SensorConfig tuned to the active profile."""
    from script.Gazebo import sensor

    return sensor.SensorConfig(
        enable_3d_lidar=True,
        lidar_3d_h_samples=profile.lidar_3d_h_samples,
        lidar_3d_v_samples=profile.lidar_vertical_samples,
        lidar_3d_update_rate=profile.lidar_3d_fps,
        enable_fpv_rgbd=True,
        fpv_width=profile.fpv_width,
        fpv_height=profile.fpv_height,
        fpv_update_rate=profile.fpv_fps,
        tpv_width=profile.tpv_width,
        tpv_height=profile.tpv_height,
        tpv_update_rate=profile.tpv_fps,
    )


def get_overhead_tf_spec(camera_z: float) -> Tuple[str, str, Tuple[float, float, float, float, float, float]]:
    return ("odom", OVERHEAD_FRAME_ID, (0.0, 0.0, camera_z, 0.0, 1.5707963, 1.5707963))


_SAVED_VIEWS_YAML = """    Saved:
      - Class: rviz_default_plugins/Orbit
        Distance: 7.5
        Focal Point:
          X: 0
          Y: 0
          Z: 0.15
        Name: 1_3D_Perspective
        Pitch: 0.65
        Target Frame: <Fixed Frame>
        Yaw: 2.35
      - Class: rviz_default_plugins/Orbit
        Distance: 17.5
        Focal Point:
          X: 0
          Y: 0
          Z: 0.375
        Name: 2_TopDown_Gazebo_POV
        Pitch: 1.56
        Target Frame: <Fixed Frame>
        Yaw: -1.5708"""


def write_optimized_rviz_config(
    config_path: Path,
    profile: OptimizationProfile,
    force_overwrite: bool = False,
) -> Path:
    """Mode 1 (misi6.rviz): Interactive 3D perspective + MOGI-ROS crisp 3D LiDAR."""
    if config_path.exists() and not force_overwrite:
        existing = config_path.read_text(encoding="utf-8")
        if "2_TopDown_Gazebo_POV" in existing and "/lidar_3d/map" in existing:
            return config_path

    rviz_yaml = f"""Panels:
  - Class: rviz_common/Displays
    Name: Displays
  - Class: rviz_common/Views
    Name: Views
  - Class: rviz_common/Time
    Experimental: false
    Name: Time
    SyncMode: 0
    SyncSource: ""
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/Grid
      Enabled: true
      Name: Grid
      Plane Cell Count: 20
      Cell Size: 1
      Color: 160; 160; 164
    - Class: rviz_default_plugins/RobotModel
      Enabled: true
      Name: RobotModel
      Description Source: Topic
      Description Topic:
        Depth: 1
        Durability Policy: Transient Local
        Reliability Policy: Reliable
        Value: /robot_description
      Visual Enabled: true
      Collision Enabled: false
    - Class: rviz_default_plugins/TF
      Enabled: false
      Name: TF
      Show Axes: true
      Show Names: false
    - Class: rviz_default_plugins/Odometry
      Enabled: true
      Name: Odometry
      Keep: 80
      Angle Tolerance: 0.1
      Position Tolerance: 0.1
      Shape:
        Alpha: 0.9
        Color: 255; 25; 0
        Head Length: 0.06
        Head Radius: 0.03
        Shaft Length: 0.14
        Shaft Radius: 0.012
        Value: Arrow
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /odom
    - Class: rviz_default_plugins/Path
      Enabled: true
      Name: Trajectory
      Color: 0; 220; 120
      Line Style: Lines
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /trajectory
    - Class: rviz_default_plugins/Camera
      Enabled: true
      Name: Camera
      Image Rendering: background
      Overlay Alpha: 0.0
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /camera_fpv/image
    - Class: rviz_default_plugins/Image
      Enabled: false
      Name: Top-Down Maze Camera
      Normalize Range: true
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: {OVERHEAD_IMAGE_TOPIC}
    - Class: rviz_default_plugins/LaserScan
      Enabled: false
      Name: LaserScan
      Size (m): 0.03
      Style: Flat Squares
      Color Transformer: Intensity
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /scan
    - Class: rviz_imu_plugin/Imu
      Enabled: false
      Name: Imu
      Box Properties:
        Enable box: false
      Axes Properties:
        Enable axes: true
        Axes scale: 0.06
      Acceleration Properties:
        Enable acceleration: true
        Acceleration scale: 0.04
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /imu
    - - Class: rviz_default_plugins/PointCloud2
        Enabled: true
        Name: PointCloud2 Lidar
        Alpha: 0.95
        Autocompute Intensity Bounds: true
        Autocompute Value Bounds:
          Max Value: 0.78
          Min Value: 0.08
          Value: false
        Axis: Z
        Color Transformer: AxisColor
        Decay Time: 0
        Invert Rainbow: false
        Size (Pixels): 2
        Style: Points
        Use Rainbow: true
        Topic:
          Depth: 1
          Durability Policy: Volatile
          Reliability Policy: Best Effort
          Value: /lidar_3d/map
    - Class: rviz_default_plugins/PointCloud2
      Enabled: false
      Name: PointCloud2 Camera
      Alpha: 1.0
      Autocompute Value Bounds:
        Max Value: 0.80
        Min Value: 0.05
        Value: false
      Axis: Z
      Color Transformer: AxisColor
      Decay Time: {profile.camera_cloud_decay_time}
      Invert Rainbow: false
      Size (Pixels): 2
      Style: Points
      Use Rainbow: true
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /camera_fpv/points
    - Class: rviz_default_plugins/DepthCloud
      Enabled: false
      Name: DepthCloud
      Alpha: 1.0
      Decay Time: {profile.camera_cloud_decay_time}
      Size (m): 0.015
      Style: Flat Squares
      Depth Map Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /camera_fpv/depth_image
      Color Image Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /camera_fpv/image
  Enabled: true
  Global Options:
    Background Color: 48; 48; 48
    Fixed Frame: odom
    Frame Rate: {profile.rviz_fps}
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
      Hide Inactive Objects: true
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
    - Class: rviz_default_plugins/FocusCamera
    - Class: rviz_default_plugins/Measure
      Line color: 128; 128; 0
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 7.5
      Focal Point:
        X: 0
        Y: 0
        Z: 0.15
      Name: Current View
      Pitch: 0.65
      Target Frame: <Fixed Frame>
      Yaw: 2.35
{_SAVED_VIEWS_YAML}
Window Geometry:
  Height: 920
  Width: 1500
"""
    config_path.write_text(rviz_yaml, encoding="utf-8")
    return config_path


def write_lidar_topdown_rviz_config(
    config_path: Path,
    profile: OptimizationProfile,
    force_overwrite: bool = False,
) -> Path:
    """Mode 2 (misi6_lidar_top.rviz): Gazebo top-down POV, LiDAR-only, 100% interactive."""
    if config_path.exists() and not force_overwrite:
        existing = config_path.read_text(encoding="utf-8")
        if "2_TopDown_Gazebo_POV" in existing and "/lidar_3d/points" in existing:
            return config_path

    rviz_yaml = f"""Panels:
  - Class: rviz_common/Displays
    Name: Displays
  - Class: rviz_common/Views
    Name: Views
  - Class: rviz_common/Time
    Experimental: false
    Name: Time
    SyncMode: 0
    SyncSource: ""
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/Grid
      Enabled: false
      Name: Grid
      Plane Cell Count: 20
      Cell Size: 1
    - Class: rviz_default_plugins/RobotModel
      Enabled: false
      Name: RobotModel
      Description Source: Topic
      Description Topic:
        Depth: 1
        Durability Policy: Transient Local
        Reliability Policy: Reliable
        Value: /robot_description
    - Class: rviz_default_plugins/PointCloud2
      Enabled: true
      Name: PointCloud2 Lidar
      Alpha: 0.9
      Autocompute Intensity Bounds: true
      Autocompute Value Bounds:
        Max Value: 0.78
        Min Value: 0.0
        Value: false
      Axis: Z
      Color Transformer: AxisColor
      Decay Time: 60.0
      Invert Rainbow: false
      Size (Pixels): 2
      Style: Points
      Use Rainbow: true
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /lidar_3d/points
    - Class: rviz_default_plugins/LaserScan
      Enabled: false
      Name: LaserScan
      Size (m): 0.03
      Style: Flat Squares
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /scan
  Enabled: true
  Global Options:
    Background Color: 18; 18; 22
    Fixed Frame: odom
    Frame Rate: {profile.rviz_fps}
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
      Hide Inactive Objects: true
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
    - Class: rviz_default_plugins/FocusCamera
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 17.5
      Focal Point:
        X: 0
        Y: 0
        Z: 0.375
      Name: Current View
      Pitch: 1.56
      Target Frame: <Fixed Frame>
      Yaw: -1.5708
{_SAVED_VIEWS_YAML}
Window Geometry:
  Height: 920
  Width: 1500
"""
    config_path.write_text(rviz_yaml, encoding="utf-8")
    return config_path
```

<a id="file-main-py"></a>

## main.py

`main.py`

```python
#!/usr/bin/env python3
"""Mission launcher: Gazebo, DDMR (URDF + SDF), 3D LiDAR + RGB-D, MOGI-ROS RViz2, and optimizer."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import List

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

from script import DDMR, ball_spawner, maze_to_gazebo, optimize, rviz

BASE_DIR = Path(__file__).resolve().parent
WORLD_FILE = BASE_DIR / "maze_world.sdf"
WORLD_NAME = "maze_world"

# Mission switches
CONTROL_MODE = "chase"  # "chase" -> script/Controller/control.py | "teleop" | "none"
ROBOT_CONFIG = DDMR.DDMRConfig(model_name="ddmr_burger")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Misi6 DDMR Maze Simulation")
    parser.add_argument(
        "--profile",
        choices=tuple(optimize.PROFILES.keys()),
        default="balanced",
        help="Performance profile: balanced (default), low_ram (headless Gazebo), quality",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Gazebo server-only (-s) and visualize via RViz2 + top-down camera",
    )
    parser.add_argument(
        "--rviz-mode",
        choices=("3d", "top_lidar"),
        default="3d",
        help="RViz2 mode: '3d' (perspective) or 'top_lidar' (Gazebo top-down POV, LiDAR-only)",
    )
    parser.add_argument(
        "--record-bag",
        action="store_true",
        help="Record RViz2 topics to recordings/bag_<timestamp>/ for Blender-style replay",
    )
    parser.add_argument(
        "--record-mp4",
        action="store_true",
        help="Capture the interactive RViz2 window to recordings/rviz_<timestamp>.mp4",
    )
    return parser.parse_args()


def _configure_gazebo_resource_paths() -> None:
    search_paths = [str(BASE_DIR), str(BASE_DIR / "meshes")]
    existing = os.environ.get("IGN_GAZEBO_RESOURCE_PATH", "")
    if existing:
        search_paths.append(existing)
    combined = os.pathsep.join(dict.fromkeys(p for p in search_paths if p))
    os.environ["IGN_GAZEBO_RESOURCE_PATH"] = combined
    os.environ["GZ_SIM_RESOURCE_PATH"] = combined


def _create_overhead_tf_node(top_cam_z: float) -> Node:
    parent, child, (x, y, z, roll, pitch, yaw) = optimize.get_overhead_tf_spec(top_cam_z)
    return Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name=f"static_tf_{child}",
        arguments=[
            "--x", f"{x:.6f}",
            "--y", f"{y:.6f}",
            "--z", f"{z:.6f}",
            "--roll", f"{roll:.6f}",
            "--pitch", f"{pitch:.6f}",
            "--yaw", f"{yaw:.6f}",
            "--frame-id", parent,
            "--child-frame-id", child,
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )


def main() -> int:
    args = _parse_args()
    profile = optimize.get_profile(
        name=args.profile,
        headless_override=True if args.headless else None,
    )

    # 0. Enable NVIDIA RTX 3050 PRIME offload for Gazebo + RViz2
    optimize.configure_nvidia_env(profile)
    sensor_cfg = optimize.build_sensor_config(profile)

    # 1. Generate (or reuse cached) 286-wall maze_world.sdf with centered top-down camera
    maze_to_gazebo.generate_maze_sdf(output_path=WORLD_FILE, profile=profile)
    top_cam_z = optimize.get_cached_camera_z()

    # 2. Build DDMR SDF (Gazebo) + matching URDF (RViz2 RobotModel & TF tree)
    ddmr_xml = DDMR.build_ddmr_sdf(
        base_dir=BASE_DIR,
        model_name=ROBOT_CONFIG.model_name,
        config=ROBOT_CONFIG,
        sensor_config=sensor_cfg,
    )
    ddmr_urdf = DDMR.build_ddmr_urdf(
        base_dir=BASE_DIR,
        config=ROBOT_CONFIG,
        sensor_config=sensor_cfg,
    )

    sx, sy = maze_to_gazebo.get_entrance_point()
    spawn_x = f"{sx:.3f}"
    spawn_y = f"{sy:.3f}"
    spawn_z = f"{ROBOT_CONFIG.spawn_z:.3f}"

    # 3. Export resource paths and launch Ignition Gazebo 6
    _configure_gazebo_resource_paths()
    pkg_ros_gz_sim = get_package_share_directory("ros_gz_sim")
    gz_flags = "-s -r" if profile.headless_gazebo else "-r"
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_ros_gz_sim, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": f"{WORLD_FILE} {gz_flags}", "on_exit_shutdown": "true"}.items(),
    )

    # 4. Spawn DDMR at maze entrance
    spawn_robot = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-world", WORLD_NAME,
                    "-string", ddmr_xml,
                    "-name", ROBOT_CONFIG.model_name,
                    "-x", spawn_x,
                    "-y", spawn_y,
                    "-z", spawn_z,
                ],
                output="screen",
            )
        ],
    )

    # 5. ROS 2 <-> Ignition Gazebo 6 bridges (includes /scan/points & /camera_fpv/points)
    bridge_topics = list(DDMR.get_robot_bridge_topics(ROBOT_CONFIG, sensor_cfg))
    bridge_topics.append(
        f"{optimize.OVERHEAD_INFO_TOPIC}@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo"
    )
    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_topics,
        output="screen",
    )

    camera_topics = list(DDMR.get_camera_image_topics(sensor_cfg))
    camera_topics.append(optimize.OVERHEAD_IMAGE_TOPIC)
    bridge_actions: List[Node] = [
        bridge_node,
        Node(
            package="ros_gz_image",
            executable="image_bridge",
            arguments=camera_topics,
            output="screen",
        ),
    ]

    # 6. robot_state_publisher (URDF -> /robot_description + all robot TFs) + overhead camera TF
    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[{"robot_description": ddmr_urdf, "use_sim_time": True}],
        output="screen",
    )
    overhead_tf_node = _create_overhead_tf_node(top_cam_z)

    # 7. Auxiliary mission processes
    tracer_proc = ExecuteProcess(
        cmd=[
            sys.executable,
            str(BASE_DIR / "script" / "Gazebo" / "trajectory_tracer.py"),
            "--ros-args",
            "-p", "use_sim_time:=true",
            "-p", f"min_distance:={profile.trajectory_min_dist}",
            "-p", f"max_points:={profile.trajectory_max_points}",
        ],
        output="screen",
    )
    camera_proc = ExecuteProcess(
        cmd=[sys.executable, str(BASE_DIR / "script" / "Rviz" / "camera.py")],
        output="screen",
    )

    lidar_mapper_proc = ExecuteProcess(
        cmd=[
            sys.executable,
            str(BASE_DIR / "script" / "Gazebo" / "lidar_mapper.py"),
            "--ros-args",
            "-p", "use_sim_time:=true",
            "-p", "voxel_size:=0.035",
            "-p", "z_min:=0.08",
            "-p", "z_max:=0.80",
        ],
        output="screen",
    )

    actions = [
        gazebo_launch,
        spawn_robot,
        *ball_spawner.create_spawn_actions(delay=4.0),
        *bridge_actions,
        rsp_node,
        overhead_tf_node,
        rviz.create_rviz_node(profile=profile, mode=args.rviz_mode),
        TimerAction(period=4.5, actions=[tracer_proc, camera_proc, lidar_mapper_proc]),
    ]

    if args.record_bag or args.record_mp4:
        rec_cmd = [sys.executable, str(BASE_DIR / "script" / "Rviz" / "recorder.py")]
        if args.record_bag:
            rec_cmd.append("--record-bag")
        if args.record_mp4:
            rec_cmd.append("--record-mp4")
        actions.append(TimerAction(period=4.0, actions=[ExecuteProcess(cmd=rec_cmd, output="screen")]))
    
    if CONTROL_MODE == "chase":
        chaser_proc = ExecuteProcess(
            cmd=[
                sys.executable,
                str(BASE_DIR / "script" / "Controller" / "control.py"),
                "--ros-args",
                "-p", "use_sim_time:=true",
            ],
            output="screen",
        )
        actions.append(TimerAction(period=6.0, actions=[chaser_proc]))

    ls = LaunchService(noninteractive=True)
    ls.include_launch_description(LaunchDescription(actions))

    if CONTROL_MODE == "teleop":
        import wasd_teleop

        def run_teleop() -> None:
            time.sleep(6.0)
            try:
                wasd_teleop.main()
            finally:
                ls.shutdown()

        threading.Thread(target=run_teleop, daemon=True).start()

    return ls.run()


if __name__ == "__main__":
    sys.exit(main())
```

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
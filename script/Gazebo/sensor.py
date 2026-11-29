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
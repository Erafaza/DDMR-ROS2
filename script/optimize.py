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

    # RViz2 PointCloud2 visual decay (0.0 = live scan, 15.0-30.0 = persistent rainbow walls)
    lidar_decay_time: float = 15.0
    camera_cloud_decay_time: float = 8.0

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

    # RViz2 & Trajectory settings
    rviz_fps: int = 20
    trajectory_min_dist: float = 0.08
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
        rviz_fps=15,
        trajectory_min_dist=0.10,
        trajectory_max_points=1000,
    ),
    "quality": OptimizationProfile(
        name="quality",
        headless_gazebo=False,
        enable_shadows=True,
        physics_step_size=0.002,
        physics_update_rate=500,
        wall_texture_max_px=512,
        lidar_decay_time=30.0,
        camera_cloud_decay_time=15.0,
        fpv_width=640,
        fpv_height=480,
        fpv_fps=20.0,
        tpv_width=640,
        tpv_height=480,
        tpv_fps=15.0,
        top_width=640,
        top_height=640,
        top_fps=10.0,
        rviz_fps=30,
        trajectory_min_dist=0.06,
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
# 4. Natural MOGI-ROS SensorConfig & RViz2 Configuration
# ---------------------------------------------------------------------------
def build_sensor_config(profile: OptimizationProfile):
    """Keep MOGI-ROS 3D LiDAR natural (no downscaling) while tuning camera resolutions."""
    from script.Gazebo import sensor

    return sensor.SensorConfig(
        enable_lidar=True,
        enable_3d_lidar=True,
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


def _resolve_orbit_view_class() -> str:
    """Use custom Left/Middle-swapped Orbit controller if built, else standard RViz2 Orbit."""
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_prefix
        get_package_prefix("rviz_swapped_orbit")
        return "rviz_swapped_orbit/SwappedOrbit"
    except (ImportError, PackageNotFoundError):
        return "rviz_default_plugins/Orbit"


def _saved_views_yaml(orbit_cls: str) -> str:
    return f"""    Saved:
      - Class: {orbit_cls}
        Distance: 7.5
        Focal Point:
          X: 0
          Y: 0
          Z: 0.15
        Name: 1_3D_Perspective
        Pitch: 0.65
        Target Frame: <Fixed Frame>
        Yaw: 2.35
      - Class: {orbit_cls}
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
    """Mode 1 (misi6.rviz): Interactive 3D perspective + natural MOGI-ROS 3D LiDAR + smooth trajectory."""
    orbit_cls = _resolve_orbit_view_class()

    if config_path.exists() and not force_overwrite:
        existing = config_path.read_text(encoding="utf-8")
        if (
            "2_TopDown_Gazebo_POV" in existing
            and "Value: /lidar_3d/points" in existing
            and "Line Style: Billboards" in existing
            and f"Class: {orbit_cls}" in existing
            and "- - Class:" not in existing
        ):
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
      Enabled: false
      Name: Odometry
      Keep: 1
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
      Alpha: 1.0
      Buffer Length: 1
      Color: 0; 255; 0
      Line Style: Billboards
      Line Width: 0.018
      Offset:
        X: 0
        Y: 0
        Z: 0.01
      Pose Style: None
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
    - Class: rviz_default_plugins/PointCloud2
      Enabled: true
      Name: PointCloud2 Lidar
      Alpha: 1.0
      Autocompute Intensity Bounds: true
      Autocompute Value Bounds:
        Max Value: 0.78
        Min Value: 0.0
        Value: false
      Axis: Z
      Color Transformer: AxisColor
      Decay Time: {profile.lidar_decay_time}
      Invert Rainbow: false
      Size (m): 0.012
      Style: Flat Squares
      Use Rainbow: true
      Topic:
        Depth: 1
        Durability Policy: Volatile
        Reliability Policy: Best Effort
        Value: /lidar_3d/points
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
      Class: {orbit_cls}
      Distance: 7.5
      Focal Point:
        X: 0
        Y: 0
        Z: 0.15
      Name: Current View
      Pitch: 0.65
      Target Frame: <Fixed Frame>
      Yaw: 2.35
{_saved_views_yaml(orbit_cls)}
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
    """Mode 2 (misi6_lidar_top.rviz): Gazebo top-down POV, natural 3D LiDAR-only."""
    orbit_cls = _resolve_orbit_view_class()

    if config_path.exists() and not force_overwrite:
        existing = config_path.read_text(encoding="utf-8")
        if (
            "2_TopDown_Gazebo_POV" in existing
            and "Value: /lidar_3d/points" in existing
            and f"Class: {orbit_cls}" in existing
        ):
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
      Alpha: 1.0
      Autocompute Intensity Bounds: true
      Autocompute Value Bounds:
        Max Value: 0.78
        Min Value: 0.0
        Value: false
      Axis: Z
      Color Transformer: AxisColor
      Decay Time: 25.0
      Invert Rainbow: false
      Size (m): 0.012
      Style: Flat Squares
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
      Class: {orbit_cls}
      Distance: 17.5
      Focal Point:
        X: 0
        Y: 0
        Z: 0.375
      Name: Current View
      Pitch: 1.56
      Target Frame: <Fixed Frame>
      Yaw: -1.5708
{_saved_views_yaml(orbit_cls)}
Window Geometry:
  Height: 920
  Width: 1500
"""
    config_path.write_text(rviz_yaml, encoding="utf-8")
    return config_path
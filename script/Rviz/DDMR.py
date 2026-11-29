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
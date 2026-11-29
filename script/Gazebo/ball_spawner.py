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
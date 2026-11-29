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
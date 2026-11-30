#!/usr/bin/env python3
"""Mission launcher: Gazebo, DDMR (URDF + SDF), natural MOGI-ROS 3D LiDAR, RViz2, mouse swap, and SmartMazeController."""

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
        "--nav-mode",
        choices=("closest_ball", "dfs_explore"),
        default="closest_ball",
        help="Controller strategy: 'closest_ball' (BFS shortest path) or 'dfs_explore' (junction DFS)",
    )
    parser.add_argument(
        "--no-mouse-swap",
        action="store_true",
        help="Disable Python X11 Left/Middle mouse button swap inside RViz2",
    )
    parser.add_argument(
        "--rviz-left-margin",
        type=int,
        default=25,
        help="Left margin (px) kept as normal Left-Click in RViz2 (use ~280 if Displays panel is docked open)",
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

    # 5. ROS 2 <-> Ignition Gazebo 6 bridges (includes /lidar_3d/points & /camera_fpv/points)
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

    # 7. Auxiliary mission processes (natural LiDAR goes straight to RViz2; no lidar_mapper)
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

    aux_procs: List[ExecuteProcess] = [tracer_proc, camera_proc]

    actions = [
        gazebo_launch,
        spawn_robot,
        *ball_spawner.create_spawn_actions(delay=4.0),
        *bridge_actions,
        rsp_node,
        overhead_tf_node,
        rviz.create_rviz_node(profile=profile, mode=args.rviz_mode),
        TimerAction(period=4.5, actions=aux_procs),
    ]

    mouse_swap_script = BASE_DIR / "script" / "Rviz" / "mouse_swap.py"
    if not args.no_mouse_swap and mouse_swap_script.exists():
        actions.append(
            ExecuteProcess(
                cmd=[
                    sys.executable,
                    str(mouse_swap_script),
                    "--left-margin", str(args.rviz_left_margin),
                ],
                output="screen",
            )
        )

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
                "-p", f"nav_mode:={args.nav_mode}",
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
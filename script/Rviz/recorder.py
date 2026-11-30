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
    "/lidar_3d/points",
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
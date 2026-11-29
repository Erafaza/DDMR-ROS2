#!/usr/bin/env python3
"""Ball capture maneuver (360-deg orbit around target ball) + smooth virtual carry in Gazebo."""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from typing import Optional, Tuple

from geometry_msgs.msg import Twist

from script.Controller.memory import BallRecord, MazeMemory


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class BallChaser:
    """Approaches the locked ball, circles 360 deg around it, and carries it in front of DDMR."""

    def __init__(
        self,
        memory: MazeMemory,
        world_name: str = "maze_world",
        orbit_radius: float = 0.34,
        carry_offset: float = 0.24,
        ball_z: float = 0.095,
    ) -> None:
        self.memory = memory
        self.world_name = world_name
        self.orbit_radius = orbit_radius
        self.carry_offset = carry_offset
        self.ball_z = ball_z

        self._orbit_prev_angle: Optional[float] = None
        self._orbit_accumulated: float = 0.0
        self._cli = shutil.which("ign") or shutil.which("gz") or "ign"

        self._pose_busy = False
        self._last_carried_xy: Optional[Tuple[float, float]] = None

    def reset_orbit(self) -> None:
        self._orbit_prev_angle = None
        self._orbit_accumulated = 0.0

    def compute_approach_cmd(self, ball: BallRecord) -> Tuple[Twist, bool]:
        """Drive to orbit_radius standoff from the ball. Returns (Twist, arrived)."""
        dx = ball.x - self.memory.robot_x
        dy = ball.y - self.memory.robot_y
        dist = math.hypot(dx, dy)

        if dist <= self.orbit_radius + 0.05:
            self.reset_orbit()
            return Twist(), True

        target_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(target_yaw - self.memory.robot_yaw)
        cmd = Twist()
        if abs(yaw_err) > 0.35:
            cmd.angular.z = max(-1.1, min(1.1, 1.8 * yaw_err))
        else:
            cmd.linear.x = min(0.22, max(0.08, 0.55 * (dist - self.orbit_radius)))
            cmd.angular.z = max(-1.0, min(1.0, 1.8 * yaw_err))
        return cmd, False

    def compute_circle_cmd(self, ball: BallRecord) -> Tuple[Twist, bool]:
        """Orbit 360 degrees (counter-clockwise) around the target ball. Returns (Twist, done)."""
        rx = self.memory.robot_x - ball.x
        ry = self.memory.robot_y - ball.y
        cur_angle = math.atan2(ry, rx)
        dist = math.hypot(rx, ry)

        if self._orbit_prev_angle is not None:
            delta = _wrap_angle(cur_angle - self._orbit_prev_angle)
            if delta > 0.0:
                self._orbit_accumulated += delta
        self._orbit_prev_angle = cur_angle

        if self._orbit_accumulated >= (2.0 * math.pi - 0.15):
            return Twist(), True

        # Tangent heading for counter-clockwise orbit + radial correction to hold orbit_radius
        tangent_yaw = cur_angle + math.pi / 2.0
        radial_correction = max(-0.55, min(0.55, 1.6 * (dist - self.orbit_radius)))
        desired_yaw = _wrap_angle(tangent_yaw + radial_correction)
        yaw_err = _wrap_angle(desired_yaw - self.memory.robot_yaw)

        cmd = Twist()
        if abs(yaw_err) > 0.65:
            cmd.angular.z = max(-1.2, min(1.2, 2.0 * yaw_err))
        else:
            cmd.linear.x = 0.18
            cmd.angular.z = max(-1.2, min(1.2, 2.1 * yaw_err))
        return cmd, False

    def update_carried_ball_pose(self) -> None:
        """Keep the captured ball riding smoothly in front of the robot via Gazebo set_pose."""
        ball = self.memory.target_ball
        if ball is None or not self.memory.ball_captured or self._pose_busy:
            return

        bx = self.memory.robot_x + self.carry_offset * math.cos(self.memory.robot_yaw)
        by = self.memory.robot_y + self.carry_offset * math.sin(self.memory.robot_yaw)

        if self._last_carried_xy is not None:
            if math.hypot(bx - self._last_carried_xy[0], by - self._last_carried_xy[1]) < 0.025:
                return

        self._last_carried_xy = (bx, by)
        self._pose_busy = True
        threading.Thread(
            target=self._send_set_pose,
            args=(ball.name, bx, by, self.ball_z),
            daemon=True,
        ).start()

    def _send_set_pose(self, model_name: str, x: float, y: float, z: float) -> None:
        req = f'name: "{model_name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}'
        cmd = [
            self._cli, "service",
            "-s", f"/world/{self.world_name}/set_pose",
            "--reqtype", "ignition.msgs.Pose",
            "--reptype", "ignition.msgs.Boolean",
            "--timeout", "150",
            "--req", req,
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.4)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            self._pose_busy = False
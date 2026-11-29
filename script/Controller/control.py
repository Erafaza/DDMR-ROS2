#!/usr/bin/env python3
"""Sensor-free DDMR mission controller: closest ball -> 360 circle -> carry to exit -> auto-close."""

from __future__ import annotations

import math
import sys
from typing import List, Optional
from pathlib import Path
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from pathlib import Path
import sys
_ROOT_DIR = str(Path(__file__).resolve().parents[2])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from script.Controller.ball_chaser import BallChaser
from script.Controller.memory import Cell, MazeMemory
from script.Controller.plan import MazePlanner

ROOT_DIR = str(Path(__file__).resolve().parents[2])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class SmartMazeController(Node):
    """Drives DDMR from /odom + maze graph (no LiDAR/camera needed for navigation)."""

    def __init__(self) -> None:
        super().__init__("ddmr_control")
        # "closest_ball" = direct shortest path to closest ball at spawn
        # "dfs_explore"  = brute-force 3-way junctions + dead-end turn-back until spotting a ball
        self.declare_parameter("nav_mode", "closest_ball")
        self.nav_mode = str(self.get_parameter("nav_mode").value)

        self.memory = MazeMemory()
        self.planner = MazePlanner(self.memory)
        self.chaser = BallChaser(self.memory)

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, qos_profile_sensor_data)

        self.state: str = "WAIT_ODOM"
        self.waypoints: List[Cell] = []
        self.dfs_stack: List[Cell] = []
        self.pause_until: float = 0.0
        self.next_state_after_pause: str = "GO_TO_BALL"
        self.mission_done: bool = False

        # Smooth waypoint-following tuning
        self.max_lin_vel = 0.28
        self.max_ang_vel = 1.35
        self.waypoint_tol = 0.14
        self.exit_tol = 0.30

        self.create_timer(0.05, self._control_loop)  # 20 Hz
        self.get_logger().info(f"SmartMazeController started (mode={self.nav_mode}, sensor-free).")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.memory.update_pose(p.x, p.y, q.x, q.y, q.z, q.w)

    def _drive_toward_xy(self, tx: float, ty: float, tol: float) -> bool:
        """Rotate-then-drive controller toward world (tx, ty). Returns True when reached."""
        dx = tx - self.memory.robot_x
        dy = ty - self.memory.robot_y
        dist = math.hypot(dx, dy)
        if dist <= tol:
            self.cmd_pub.publish(Twist())
            return True

        desired_yaw = math.atan2(dy, dx)
        yaw_err = _wrap_angle(desired_yaw - self.memory.robot_yaw)
        cmd = Twist()

        if abs(yaw_err) > 0.30:
            # Clean in-place turn at corners/junctions so robot never scrapes brick walls
            cmd.angular.z = max(-self.max_ang_vel, min(self.max_ang_vel, 2.0 * yaw_err))
        else:
            speed = min(self.max_lin_vel, max(0.10, 0.75 * dist))
            cmd.linear.x = speed * max(0.35, 1.0 - abs(yaw_err))
            cmd.angular.z = max(-self.max_ang_vel, min(self.max_ang_vel, 1.9 * yaw_err))

        self.cmd_pub.publish(cmd)
        return False

    def _follow_waypoints(self, pause_at_junctions: bool) -> bool:
        """Follow self.waypoints cell by cell. Returns True when final waypoint is reached."""
        if not self.waypoints:
            return True

        target_cell = self.waypoints[0]
        tx, ty = self.memory.cell_to_world(target_cell)
        if self._drive_toward_xy(tx, ty, self.waypoint_tol):
            reached = self.waypoints.pop(0)
            if pause_at_junctions and self.waypoints and self.planner.is_junction(reached):
                self.memory.register_junction(reached)
                self.pause_until = self._now_sec() + 0.35
                self.next_state_after_pause = self.state
                self.state = "PAUSE_JUNCTION"
            return len(self.waypoints) == 0
        return False

    def _control_loop(self) -> None:
        if self.mission_done or not self.memory.has_odom:
            return

        # Keep carried ball synced in front of DDMR
        if self.memory.ball_captured:
            self.chaser.update_carried_ball_pose()

        if self.state == "WAIT_ODOM":
            start_cell = self.memory.current_cell()
            if not self.memory.balls:
                self.memory.load_spawned_balls()
            if not self.memory.balls:
                return  # Wait briefly until ball_spawner writes .cache/balls.json

            if self.nav_mode == "dfs_explore":
                self.state = "DFS_EXPLORE"
                self.get_logger().info(f"Starting DFS junction exploration from cell {start_cell}.")
            else:
                ball, path = self.planner.select_closest_ball(start_cell)
                if ball is None:
                    return
                self.memory.lock_target_ball(ball)
                self.waypoints = path[1:] if len(path) > 1 else path
                self.state = "GO_TO_BALL"
                self.get_logger().info(
                    f"Locked closest ball '{ball.name}' at {ball.cell} ({len(path) - 1} steps)."
                )
            return

        if self.state == "PAUSE_JUNCTION":
            self.cmd_pub.publish(Twist())
            if self._now_sec() >= self.pause_until:
                self.state = self.next_state_after_pause
            return

        if self.state == "DFS_EXPLORE":
            # Lock onto the first ball encountered within 1 cell
            cur = self.memory.current_cell()
            for ball in self.memory.balls:
                if math.hypot(ball.x - self.memory.robot_x, ball.y - self.memory.robot_y) < 1.35:
                    self.memory.lock_target_ball(ball)
                    self.waypoints = self.planner.find_path(cur, ball.cell)[1:]
                    self.state = "GO_TO_BALL"
                    self.get_logger().info(f"Spotted '{ball.name}' during exploration -> locking on.")
                    return

            if not self.waypoints:
                nxt = self.planner.next_dfs_step(cur, self.dfs_stack)
                if nxt is not None:
                    self.waypoints = [nxt]
            self._follow_waypoints(pause_at_junctions=True)
            return

        if self.state == "GO_TO_BALL":
            # Stop one cell before or inside the ball's cell, then hand off to BallChaser
            ball = self.memory.target_ball
            if ball is None:
                return
            dist_to_ball = math.hypot(ball.x - self.memory.robot_x, ball.y - self.memory.robot_y)
            if dist_to_ball <= 0.65 or self._follow_waypoints(pause_at_junctions=True):
                self.cmd_pub.publish(Twist())
                self.state = "APPROACH_BALL"
                self.get_logger().info(f"Reached '{ball.name}' neighborhood -> approaching to circle.")
            return

        if self.state == "APPROACH_BALL":
            ball = self.memory.target_ball
            if ball is None:
                return
            cmd, arrived = self.chaser.compute_approach_cmd(ball)
            self.cmd_pub.publish(cmd)
            if arrived:
                self.state = "CIRCLE_BALL"
                self.get_logger().info(f"Circling 360 deg around '{ball.name}'...")
            return

        if self.state == "CIRCLE_BALL":
            ball = self.memory.target_ball
            if ball is None:
                return
            cmd, done = self.chaser.compute_circle_cmd(ball)
            self.cmd_pub.publish(cmd)
            if done:
                self.memory.ball_captured = True
                cur = self.memory.current_cell()
                exit_path = self.planner.plan_to_exit(cur)
                self.waypoints = exit_path[1:] if len(exit_path) > 1 else exit_path
                self.state = "DELIVER_TO_EXIT"
                self.get_logger().info(
                    f"Captured '{ball.name}'! Carrying to finish line {self.planner.layout.exit_cell} "
                    f"({len(self.waypoints)} steps)."
                )
            return

        if self.state == "DELIVER_TO_EXIT":
            done = self._follow_waypoints(pause_at_junctions=False)
            ex, ey = self.memory.cell_to_world(self.planner.layout.exit_cell)
            if done or math.hypot(ex - self.memory.robot_x, ey - self.memory.robot_y) <= self.exit_tol:
                self.cmd_pub.publish(Twist())
                self.mission_done = True
                self.get_logger().info("MISSION COMPLETE: Ball delivered to finish line! Shutting down.")
                rclpy.shutdown()


def main() -> int:
    rclpy.init()
    node = SmartMazeController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
            node.destroy_node()
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
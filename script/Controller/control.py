#!/usr/bin/env python3
"""Autonomous DDMR controller: LiDAR obstacle avoidance + Follow-The-Gap + FPV red ball chasing."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan


class BallChaserController(Node):
    """Chases red balls while using 360-degree LiDAR for safe maze navigation and obstacle avoidance."""

    def __init__(self) -> None:
        super().__init__("ddmr_control")

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_fpv/image", self._image_cb, qos_profile_sensor_data)

        self._latest_scan: Optional[LaserScan] = None
        self._ball_bearing: Optional[float] = None  # normalized [-1.0 (left), +1.0 (right)]
        self._ball_area: float = 0.0
        self._last_ball_time: float = 0.0

        # Tunable limits
        self.max_lin_vel = 0.24
        self.chase_lin_vel = 0.26
        self.max_ang_vel = 1.4
        self.safe_front_dist = 0.30
        self.critical_front_dist = 0.20

        self.create_timer(0.05, self._control_loop)  # 20 Hz
        self.get_logger().info("DDMR control node started (LiDAR navigation + red ball chasing).")

    def _scan_cb(self, msg: LaserScan) -> None:
        self._latest_scan = msg

    def _image_cb(self, msg: Image) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Red wraps around hue 0/180 in OpenCV HSV
        mask1 = cv2.inRange(hsv, np.array([0, 110, 70]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([170, 110, 70]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < 120.0:
            return

        moments = cv2.moments(largest)
        if moments["m00"] <= 0:
            return

        cx = moments["m10"] / moments["m00"]
        # Normalized horizontal error: negative = ball is left, positive = ball is right
        self._ball_bearing = (cx - (msg.width / 2.0)) / (msg.width / 2.0)
        self._ball_area = area
        self._last_ball_time = self.get_clock().now().nanoseconds * 1e-9

    def _extract_lidar_sectors(self, scan: LaserScan) -> Tuple[float, float, float, float]:
        """Compute (front_min, left_avg, right_avg, best_gap_angle_rad) from LaserScan."""
        ranges = np.array(scan.ranges, dtype=np.float32)
        n = len(ranges)
        angles = scan.angle_min + np.arange(n, dtype=np.float32) * scan.angle_increment
        # Wrap angles into [-pi, +pi] where 0 = straight ahead, + = left, - = right
        angles = np.arctan2(np.sin(angles), np.cos(angles))

        valid = np.where(np.isfinite(ranges) & (ranges >= scan.range_min), ranges, scan.range_max)
        valid = np.clip(valid, scan.range_min, scan.range_max)

        front_mask = np.abs(angles) <= math.radians(32)
        left_mask = (angles > math.radians(32)) & (angles <= math.radians(105))
        right_mask = (angles < -math.radians(32)) & (angles >= -math.radians(105))

        front_min = float(np.min(valid[front_mask])) if np.any(front_mask) else scan.range_max
        left_avg = float(np.mean(valid[left_mask])) if np.any(left_mask) else scan.range_max
        right_avg = float(np.mean(valid[right_mask])) if np.any(right_mask) else scan.range_max

        # Follow-The-Gap in the forward +/-95 deg cone for smooth maze exploration
        cone_mask = np.abs(angles) <= math.radians(95)
        cone_ranges = valid[cone_mask]
        cone_angles = angles[cone_mask]

        if cone_ranges.size > 0:
            kernel = np.ones(7, dtype=np.float32) / 7.0
            smoothed = np.convolve(cone_ranges, kernel, mode="same")
            best_idx = int(np.argmax(smoothed))
            best_gap_angle = float(cone_angles[best_idx])
        else:
            best_gap_angle = 0.0

        return front_min, left_avg, right_avg, best_gap_angle

    def _control_loop(self) -> None:
        if self._latest_scan is None:
            return

        front_min, left_avg, right_avg, best_gap_angle = self._extract_lidar_sectors(self._latest_scan)
        now = self.get_clock().now().nanoseconds * 1e-9
        ball_visible = (self._ball_bearing is not None) and ((now - self._last_ball_time) < 0.6)

        cmd = Twist()

        # 1. Hard LiDAR wall-avoidance guard (unless actively closing in on a centered red ball)
        if front_min < self.critical_front_dist and not (ball_visible and abs(self._ball_bearing or 0.0) < 0.25):
            cmd.linear.x = -0.06
            cmd.angular.z = 1.0 if left_avg >= right_avg else -1.0
        elif front_min < self.safe_front_dist and not ball_visible:
            cmd.linear.x = 0.04
            cmd.angular.z = 1.1 if left_avg >= right_avg else -1.1
        elif ball_visible and self._ball_bearing is not None:
            # 2. Chase detected red ball while respecting LiDAR side walls
            ang_cmd = -1.65 * self._ball_bearing
            side_bias = float(np.clip((left_avg - right_avg) * 0.35, -0.45, 0.45))
            if front_min < 0.40:
                ang_cmd += side_bias

            cmd.angular.z = float(np.clip(ang_cmd, -self.max_ang_vel, self.max_ang_vel))
            speed_scale = max(0.35, 1.0 - 0.6 * abs(self._ball_bearing))
            cmd.linear.x = self.chase_lin_vel * speed_scale
        else:
            # 3. LiDAR Follow-The-Gap maze exploration until a ball enters view
            ang_cmd = float(np.clip(1.35 * best_gap_angle, -self.max_ang_vel, self.max_ang_vel))
            turn_slowdown = max(0.30, 1.0 - 0.55 * abs(ang_cmd) / self.max_ang_vel)
            cmd.linear.x = self.max_lin_vel * turn_slowdown
            cmd.angular.z = ang_cmd

        self.cmd_pub.publish(cmd)


def main() -> None:
    rclpy.init()
    node = BallChaserController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
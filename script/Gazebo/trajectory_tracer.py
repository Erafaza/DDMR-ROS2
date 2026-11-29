#!/usr/bin/env python3
import math

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class TrajectoryTracer(Node):
    def __init__(self) -> None:
        super().__init__("trajectory_tracer")
        self.declare_parameter("min_distance", 0.05)
        self.declare_parameter("max_points", 1500)

        self.min_dist = float(self.get_parameter("min_distance").value)
        self.max_points = int(self.get_parameter("max_points").value)
        self._last_xy = None

        self.path_pub = self.create_publisher(Path, "/trajectory", qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.odom_cb, qos_profile_sensor_data)
        self.path = Path()
        self.path.header.frame_id = "odom"

    def odom_cb(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self._last_xy is not None:
            if math.hypot(x - self._last_xy[0], y - self._last_xy[1]) < self.min_dist:
                return
        self._last_xy = (x, y)

        frame_id = msg.header.frame_id or "odom"
        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = frame_id
        pose.pose = msg.pose.pose

        self.path.header.stamp = msg.header.stamp
        self.path.header.frame_id = frame_id
        self.path.poses.append(pose)
        if len(self.path.poses) > self.max_points:
            self.path.poses.pop(0)
        self.path_pub.publish(self.path)


def main() -> None:
    rclpy.init()
    node = TrajectoryTracer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
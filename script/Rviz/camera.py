#!/usr/bin/env python3
"""Triple-POV OpenCV camera viewer for DDMR (1: FPV | 2: TPV | 3: TOP | 4: Split | Q: Quit)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

WINDOW_TITLE = "DDMR Cameras (1: FPV | 2: TPV | 3: TOP | 4: Split | Q: Quit)"


def _ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if msg.encoding not in ("rgb8", "bgr8"):
        return None
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img.copy()


def _placeholder(label: str, width: int = 480, height: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        canvas,
        f"Waiting for {label}...",
        (30, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _overlay_label(frame: np.ndarray, label: str) -> np.ndarray:
    out = frame.copy()
    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(out, (10, 10), (34 + tw, 42), (20, 20, 20), -1)
    cv2.putText(
        out,
        label,
        (22, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return out


def _resize_to_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == target_h:
        return frame
    new_w = max(1, int(round(w * (target_h / float(h)))))
    return cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)


class TripleCameraViewer(Node):
    """Stores latest FPV, TPV, and Top-Down frames for smooth main-thread rendering."""

    def __init__(self) -> None:
        super().__init__("ddmr_camera_viewer")
        self.fpv: Optional[np.ndarray] = None
        self.tpv: Optional[np.ndarray] = None
        self.top: Optional[np.ndarray] = None
        self.mode: int = 4  # 1 = FPV, 2 = TPV, 3 = TOP, 4 = 3-Way Split

        self.create_subscription(Image, "/camera_fpv/image", self._fpv_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_tpv/image", self._tpv_cb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera_top/image", self._top_cb, qos_profile_sensor_data)

    def _fpv_cb(self, msg: Image) -> None:
        self.fpv = _ros_image_to_bgr(msg)

    def _tpv_cb(self, msg: Image) -> None:
        self.tpv = _ros_image_to_bgr(msg)

    def _top_cb(self, msg: Image) -> None:
        self.top = _ros_image_to_bgr(msg)


def main() -> None:
    rclpy.init()
    node = TripleCameraViewer()

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, 1320, 360)

    # Track whether the window has actually been mapped by KDE/X11 before checking close events
    window_seen = False

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)

            fpv_raw = node.fpv if node.fpv is not None else _placeholder("FPV", 480, 360)
            tpv_raw = node.tpv if node.tpv is not None else _placeholder("TPV", 480, 360)
            top_raw = node.top if node.top is not None else _placeholder("TOP", 360, 360)

            if node.mode == 1:
                display = _overlay_label(fpv_raw, "FPV")
            elif node.mode == 2:
                display = _overlay_label(tpv_raw, "TPV")
            elif node.mode == 3:
                display = _overlay_label(top_raw, "TOP")
            else:
                target_h = fpv_raw.shape[0]
                fpv_panel = _overlay_label(_resize_to_height(fpv_raw, target_h), "FPV")
                tpv_panel = _overlay_label(_resize_to_height(tpv_raw, target_h), "TPV")
                top_panel = _overlay_label(_resize_to_height(top_raw, target_h), "TOP")
                display = np.hstack((fpv_panel, tpv_panel, top_panel))

            cv2.imshow(WINDOW_TITLE, display)
            key = cv2.waitKey(15) & 0xFF
            if key == ord("1"):
                node.mode = 1
            elif key == ord("2"):
                node.mode = 2
            elif key == ord("3"):
                node.mode = 3
            elif key == ord("4"):
                node.mode = 4
            elif key in (ord("q"), ord("Q"), 27):
                break

            visible = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                window_seen = True
            elif window_seen and visible < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Pure-Python X11 helper: swaps Left-Click (pan X/Y) and Middle-Click (rotate) inside RViz2's 3D viewport,
with an optional click-through PyQt5 overlay for the bottom status bar."""

from __future__ import annotations

import argparse
import atexit
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

_HEX_ID_RE = re.compile(r"\b(0x[0-9a-fA-F]+)\b")
_CHILD_RE = re.compile(
    r"\b(0x[0-9a-fA-F]+)\b.*?\s+(\d+)x(\d+)[+-]-?\d+[+-]-?\d+\s+[+]?(-?\d+)[+]?(-?\d+)"
)


@dataclass
class _OverlayState:
    visible: bool = False
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0


def _run(cmd: List[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.stdout


def _find_pointer_devices() -> Dict[str, List[str]]:
    """Return {device_id: original_button_map} for real X11 slave pointer devices."""
    devices: Dict[str, List[str]] = {}
    out = _run(["xinput", "list"])
    for line in out.splitlines():
        if "slave  pointer" not in line:
            continue
        if "XTEST" in line or "Keyboard" in line:
            continue
        match = re.search(r"id=(\d+)", line)
        if not match:
            continue
        dev_id = match.group(1)
        bmap = _run(["xinput", "get-button-map", dev_id]).strip().split()
        if len(bmap) >= 3:
            devices[dev_id] = bmap
    return devices


def _apply_map(devices: Dict[str, List[str]], swapped: bool) -> None:
    for dev_id, orig in devices.items():
        bmap = list(orig)
        if swapped:
            bmap[0], bmap[1] = bmap[1], bmap[0]
        subprocess.run(
            ["xinput", "set-button-map", dev_id, *bmap],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _any_swap_button_down(devices: Dict[str, List[str]]) -> bool:
    """Return True if Left (1) or Middle (2) button is currently held on any pointer device."""
    for dev_id in devices:
        state = _run(["xinput", "--query-state", dev_id])
        if "button[1]=down" in state or "button[2]=down" in state:
            return True
    return False


def _get_mouse_state() -> Optional[Tuple[int, int, int]]:
    """Return (mouse_x, mouse_y, window_id_under_cursor) in a single xdotool call."""
    out = _run(["xdotool", "getmouselocation", "--shell"])
    mx = re.search(r"X=(-?\d+)", out)
    my = re.search(r"Y=(-?\d+)", out)
    mw = re.search(r"WINDOW=(\d+)", out)
    if not (mx and my and mw):
        return None
    return int(mx.group(1)), int(my.group(1)), int(mw.group(1))


def _get_active_wid() -> Optional[int]:
    out = _run(["xdotool", "getactivewindow"]).strip()
    return int(out) if out.isdigit() else None


def _is_viewable(wid: int) -> bool:
    return "Map State: IsViewable" in _run(["xwininfo", "-id", str(wid)])


def _query_rviz_windows(
    left_margin: int,
    right_margin: int,
    top_margin: int,
    bottom_margin: int,
) -> List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Set[int], bool]]:
    """Return [(win_rect, viewport_rect, all_rviz_wids, used_child_rect)] for visible RViz2 windows."""
    results: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Set[int], bool]] = []
    out = _run(["xdotool", "search", "--onlyvisible", "--name", "RViz"])

    for raw_wid in out.splitlines():
        raw_wid = raw_wid.strip()
        if not raw_wid.isdigit():
            continue

        info = _run(["xwininfo", "-id", raw_wid])
        mx = re.search(r"Absolute upper-left X:\s+(-?\d+)", info)
        my = re.search(r"Absolute upper-left Y:\s+(-?\d+)", info)
        mw = re.search(r"Width:\s+(\d+)", info)
        mh = re.search(r"Height:\s+(\d+)", info)
        if not (mx and my and mw and mh):
            continue

        wx, wy = int(mx.group(1)), int(my.group(1))
        ww, wh = int(mw.group(1)), int(mh.group(1))
        if ww < 200 or wh < 200:
            continue

        win_rect = (wx, wy, ww, wh)
        all_wids: Set[int] = {int(raw_wid)}
        candidates: List[Tuple[int, int, int, int, int]] = []  # (cid, cw, ch, cx, cy)

        tree = _run(["xwininfo", "-id", raw_wid, "-tree"])
        in_children = False
        for line in tree.splitlines():
            if "children:" in line or "child:" in line:
                in_children = True
                continue
            if not in_children:
                continue

            m_hex = _HEX_ID_RE.search(line)
            if m_hex:
                all_wids.add(int(m_hex.group(1), 16))

            m_child = _CHILD_RE.search(line)
            if not m_child:
                continue
            cid = int(m_child.group(1), 16)
            cw, ch = int(m_child.group(2)), int(m_child.group(3))
            cx, cy = int(m_child.group(4)), int(m_child.group(5))

            if cw < 80 or ch < 150:
                continue
            if ch >= wh - 40 and cw >= ww - 20:
                continue
            if cy < wy + 35 or (cy + ch) > (wy + wh - 10):
                continue

            candidates.append((cid, cw, ch, cx, cy))

        viewport_rect: Optional[Tuple[int, int, int, int]] = None
        candidates.sort(key=lambda item: (item[2], item[1]), reverse=True)
        for cid, cw, ch, cx, cy in candidates:
            if _is_viewable(cid):
                viewport_rect = (cx + 2, cy + 2, max(1, cw - 4), max(1, ch - 4))
                break

        if viewport_rect is not None:
            results.append((win_rect, viewport_rect, all_wids, True))
        else:
            fallback = (
                wx + left_margin,
                wy + top_margin,
                max(1, ww - left_margin - right_margin),
                max(1, wh - top_margin - bottom_margin),
            )
            results.append((win_rect, fallback, all_wids, False))

    return results


def _run_swap_loop(
    args: argparse.Namespace,
    devices: Dict[str, List[str]],
    stop_event: threading.Event,
    overlay_lock: threading.Lock,
    overlay_state: _OverlayState,
    track_overlay: bool,
) -> None:
    is_swapped = False
    poll_sec = max(0.015, args.poll_ms / 1000.0)
    rviz_windows: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], Set[int], bool]] = []
    last_refresh = 0.0
    refresh_interval = 0.25 if track_overlay else 0.5
    last_logged_rect: Optional[Tuple[int, int, int, int]] = None

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now - last_refresh >= refresh_interval:
                rviz_windows = _query_rviz_windows(
                    args.left_margin, args.right_margin, args.top_margin, args.bottom_margin
                )
                last_refresh = now
                if rviz_windows:
                    _, rect, _, used_child = rviz_windows[0]
                    if rect != last_logged_rect:
                        mode = "dynamic 3D viewport" if used_child else "fallback margins"
                        print(f"[mouse_swap] Tracking RViz2 ({mode}): rect={rect}")
                        last_logged_rect = rect

            mouse = _get_mouse_state() if rviz_windows else None
            should_swap = False

            if mouse is not None:
                mx, my, under_wid = mouse
                for _, (vx, vy, vw, vh), all_wids, _ in rviz_windows:
                    if under_wid in all_wids:
                        should_swap = (vx <= mx <= vx + vw) and (vy <= my <= vy + vh)
                        break

            if should_swap != is_swapped:
                if not _any_swap_button_down(devices):
                    _apply_map(devices, swapped=should_swap)
                    is_swapped = should_swap

            if track_overlay:
                active_wid = _get_active_wid() if rviz_windows else None
                new_vis = False
                ox = oy = ow = oh = 0
                if active_wid is not None:
                    for (wx, wy, ww, wh), _, all_wids, _ in rviz_windows:
                        if active_wid in all_wids:
                            ow = max(120, ww - args.overlay_left - args.overlay_right)
                            oh = args.overlay_height
                            ox = wx + args.overlay_left
                            oy = wy + wh - oh - args.overlay_bottom
                            new_vis = True
                            break
                with overlay_lock:
                    overlay_state.visible = new_vis
                    overlay_state.x = ox
                    overlay_state.y = oy
                    overlay_state.w = ow
                    overlay_state.h = oh

            stop_event.wait(poll_sec)
    finally:
        if is_swapped:
            _apply_map(devices, swapped=False)


def _run_qt_overlay(
    args: argparse.Namespace,
    stop_event: threading.Event,
    overlay_lock: threading.Lock,
    overlay_state: _OverlayState,
) -> bool:
    """Run a frameless, click-through PyQt5 label over RViz2's bottom status bar."""
    try:
        from PyQt5 import QtCore, QtWidgets
    except ImportError:
        print("[mouse_swap] PyQt5 not installed; running mouse swap without status bar overlay.")
        return False

    app = QtWidgets.QApplication([sys.argv[0]])

    flags = (
        QtCore.Qt.FramelessWindowHint
        | QtCore.Qt.WindowStaysOnTopHint
        | QtCore.Qt.Tool
        | QtCore.Qt.WindowDoesNotAcceptFocus
    )
    if hasattr(QtCore.Qt, "WindowTransparentForInput"):
        flags |= QtCore.Qt.WindowTransparentForInput

    win = QtWidgets.QWidget(None, flags)
    win.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
    win.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
    win.setStyleSheet(
        f"background-color: {args.overlay_bg}; color: #eff0f1;"
    )

    layout = QtWidgets.QHBoxLayout(win)
    layout.setContentsMargins(6, 0, 6, 0)
    label = QtWidgets.QLabel(
        "<b>Left-Click:</b> Move X/Y. &nbsp;<b>Middle-Click:</b> Rotate. &nbsp;"
        "<b>Right-Click/Mouse Wheel:</b> Zoom. &nbsp;<b>Shift:</b> More options.",
        win,
    )
    label.setAlignment(QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft)
    label.setStyleSheet("background: transparent; color: #eff0f1; font-size: 9pt;")
    layout.addWidget(label)

    last_geom: Optional[Tuple[int, int, int, int]] = None

    def sync_overlay() -> None:
        nonlocal last_geom
        if stop_event.is_set():
            win.hide()
            app.quit()
            return
        with overlay_lock:
            vis = overlay_state.visible
            geom = (overlay_state.x, overlay_state.y, overlay_state.w, overlay_state.h)

        if vis:
            if geom != last_geom:
                win.setGeometry(*geom)
                last_geom = geom
            if not win.isVisible():
                win.show()
        else:
            if win.isVisible():
                win.hide()

    timer = QtCore.QTimer()
    timer.timeout.connect(sync_overlay)
    timer.start(50)

    print("[mouse_swap] Status bar overlay enabled (PyQt5 click-through).")
    app.exec_()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Swap Left/Middle mouse buttons inside RViz2 3D viewport.")
    parser.add_argument("--top-margin", type=int, default=95, help="Fallback top margin (px)")
    parser.add_argument("--bottom-margin", type=int, default=45, help="Fallback bottom margin (px)")
    parser.add_argument("--left-margin", type=int, default=25, help="Fallback left margin (px)")
    parser.add_argument("--right-margin", type=int, default=25, help="Fallback right margin (px)")
    parser.add_argument("--poll-ms", type=int, default=40, help="Pointer polling interval in milliseconds")
    parser.add_argument("--no-overlay", action="store_true", help="Disable the PyQt5 status bar overlay")
    parser.add_argument("--overlay-left", type=int, default=58, help="Overlay left offset past Reset button (px)")
    parser.add_argument("--overlay-right", type=int, default=78, help="Overlay right offset before FPS text (px)")
    parser.add_argument("--overlay-height", type=int, default=26, help="Overlay height (px)")
    parser.add_argument("--overlay-bottom", type=int, default=4, help="Overlay gap from bottom window edge (px)")
    parser.add_argument("--overlay-bg", type=str, default="#31363b", help="Overlay background hex color")
    args = parser.parse_args()

    session_type = os.environ.get("XDG_SESSION_TYPE", "unknown").lower()
    if session_type == "wayland":
        print("[mouse_swap] WARNING: Wayland session detected; X11 xinput button remapping may not apply.")

    missing = [t for t in ("xinput", "xdotool", "xwininfo") if not shutil.which(t)]
    if missing:
        print(f"[mouse_swap] Missing X11 tools: {', '.join(missing)}. Install with:")
        print("  sudo apt install -y xinput xdotool x11-utils")
        return 1

    devices = _find_pointer_devices()
    if not devices:
        print("[mouse_swap] No X11 pointer devices found.")
        return 1

    stop_event = threading.Event()
    overlay_lock = threading.Lock()
    overlay_state = _OverlayState()

    def shutdown(*_args) -> None:
        stop_event.set()
        _apply_map(devices, swapped=False)

    atexit.register(shutdown)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    print(
        f"[mouse_swap] Active ({session_type}) for {len(devices)} pointer device(s). "
        "Left=Pan X/Y, Middle=Rotate inside RViz2 3D viewport."
    )

    use_overlay = not args.no_overlay
    if use_overlay:
        worker = threading.Thread(
            target=_run_swap_loop,
            args=(args, devices, stop_event, overlay_lock, overlay_state, True),
            daemon=True,
        )
        worker.start()
        ran_qt = _run_qt_overlay(args, stop_event, overlay_lock, overlay_state)
        if not ran_qt:
            try:
                while not stop_event.is_set() and worker.is_alive():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                pass
        stop_event.set()
        worker.join(timeout=1.0)
    else:
        try:
            _run_swap_loop(args, devices, stop_event, overlay_lock, overlay_state, False)
        except KeyboardInterrupt:
            pass

    shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
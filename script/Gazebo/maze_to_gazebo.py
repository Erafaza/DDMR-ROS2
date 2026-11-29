#!/usr/bin/env python3
"""Parse Image/maze_image.webp into an expanded, seamlessly stitched brick-wall Gazebo world."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple, Union

import cv2
import numpy as np

import script.Gazebo.sensor as sensor

BASE_DIR = Path(__file__).resolve().parents[2]
IMAGE_DIR = BASE_DIR / "Image"
MAZE_IMAGE_PATH = IMAGE_DIR / "maze_image.webp"
WALL_TEXTURE_PATH = IMAGE_DIR / "texture_wall.png"
DEFAULT_WORLD_PATH = BASE_DIR / "maze_world.sdf"

# Expanded maze dimensions (roomy corridors for TurtleBot3 Burger + crisp stitched bricks)
CELL_SIZE = 1.20        # meters between adjacent wall centerlines
WALL_THICKNESS = 0.10   # meters
WALL_HEIGHT = 0.75      # meters


@dataclass(frozen=True)
class MazeLayout:
    """Parsed grid topology of thin horizontal/vertical walls and openings."""

    rows: int
    cols: int
    h_walls: Tuple[Tuple[int, int], ...]  # (row_line_idx [0..rows], col_idx [0..cols-1])
    v_walls: Tuple[Tuple[int, int], ...]  # (row_idx [0..rows-1], col_line_idx [0..cols])
    entrance_cell: Tuple[int, int]        # (row_idx, col_idx)
    exit_cell: Tuple[int, int]            # (row_idx, col_idx)


_CACHED_LAYOUT: Optional[MazeLayout] = None


def _resolve_maze_image() -> Optional[Path]:
    if MAZE_IMAGE_PATH.exists():
        return MAZE_IMAGE_PATH
    if not IMAGE_DIR.exists():
        return None
    for pattern in ("*maze*.webp", "*maze*.png", "*maze*.jpg", "*.webp", "*.png", "*.jpg"):
        for candidate in sorted(IMAGE_DIR.glob(pattern)):
            if "texture" not in candidate.name.lower():
                return candidate
    return None


def _find_line_peaks(projection: np.ndarray, min_val: float = 0.15, min_dist: int = 16) -> List[int]:
    idx = np.where(projection >= min_val)[0]
    if idx.size == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > min_dist)[0] + 1)
    return [int(np.round(np.mean(g))) for g in groups]


def _parse_maze_image(img_path: Path) -> Optional[MazeLayout]:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    # Keep only black maze lines (ignores white background and red arrows)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    black = (b < 80) & (g < 80) & (r < 80)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(black.astype(np.uint8), connectivity=8)
    img_h, img_w = black.shape
    maze_mask = np.zeros_like(black)
    for lbl in range(1, num_labels):
        _, _, bw, bh, area = stats[lbl]
        if bw < img_w * 0.98 and bh < img_h * 0.98 and area >= 100:
            maze_mask |= (labels == lbl)

    ys, xs = np.where(maze_mask) if np.any(maze_mask) else np.where(black)
    if ys.size == 0 or xs.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = (maze_mask if np.any(maze_mask) else black)[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = crop.shape

    min_gap = max(12, min(ch, cw) // 25)
    r_lines = _find_line_peaks(crop.mean(axis=1), min_val=0.15, min_dist=min_gap)
    c_lines = _find_line_peaks(crop.mean(axis=0), min_val=0.15, min_dist=min_gap)

    if len(r_lines) < 3 or len(c_lines) < 3:
        return None

    rows = len(r_lines) - 1
    cols = len(c_lines) - 1
    band_half = max(2, min(ch, cw) // 140)

    h_walls: List[Tuple[int, int]] = []
    for r_idx, ry in enumerate(r_lines):
        for c_idx in range(cols):
            cx0, cx1 = c_lines[c_idx], c_lines[c_idx + 1]
            margin = max(2, int((cx1 - cx0) * 0.20))
            band = crop[max(0, ry - band_half) : min(ch, ry + band_half + 1), cx0 + margin : cx1 - margin]
            if band.size > 0 and float(band.any(axis=0).mean()) > 0.60:
                h_walls.append((r_idx, c_idx))

    v_walls: List[Tuple[int, int]] = []
    for c_idx, cx in enumerate(c_lines):
        for r_idx in range(rows):
            ry0, ry1 = r_lines[r_idx], r_lines[r_idx + 1]
            margin = max(2, int((ry1 - ry0) * 0.20))
            band = crop[ry0 + margin : ry1 - margin, max(0, cx - band_half) : min(cw, cx + band_half + 1)]
            if band.size > 0 and float(band.any(axis=1).mean()) > 0.60:
                v_walls.append((r_idx, c_idx))

    v_set = set(v_walls)
    left_open = [r_idx for r_idx in range(rows) if (r_idx, 0) not in v_set]
    right_open = [r_idx for r_idx in range(rows) if (r_idx, cols) not in v_set]

    entrance_cell = (left_open[0], 0) if left_open else (0, 0)
    exit_cell = (right_open[-1], cols - 1) if right_open else (rows - 1, cols - 1)

    return MazeLayout(
        rows=rows,
        cols=cols,
        h_walls=tuple(h_walls),
        v_walls=tuple(v_walls),
        entrance_cell=entrance_cell,
        exit_cell=exit_cell,
    )


def _default_fallback_layout() -> MazeLayout:
    rows, cols = 6, 6
    h_walls = [(0, c) for c in range(cols)] + [(rows, c) for c in range(cols)]
    v_walls = [(r, 0) for r in range(rows) if r != 1] + [(r, cols) for r in range(rows) if r != rows - 2]
    return MazeLayout(
        rows=rows,
        cols=cols,
        h_walls=tuple(h_walls),
        v_walls=tuple(v_walls),
        entrance_cell=(1, 0),
        exit_cell=(rows - 2, cols - 1),
    )


def get_maze_layout(image_path: Optional[Path] = None) -> MazeLayout:
    """Load and cache the parsed maze layout from Image/maze_image.webp."""
    global _CACHED_LAYOUT
    if image_path is None and _CACHED_LAYOUT is not None:
        return _CACHED_LAYOUT

    src = image_path or _resolve_maze_image()
    layout = _parse_maze_image(src) if src is not None else None
    if layout is None:
        layout = _default_fallback_layout()

    if image_path is None:
        _CACHED_LAYOUT = layout
    return layout


def _cell_center_world(row: int, col: int, layout: MazeLayout) -> Tuple[float, float]:
    """Convert grid cell (row, col) to world (x, y) centered around (0, 0)."""
    x = (col - layout.cols / 2.0 + 0.5) * CELL_SIZE
    y = (layout.rows / 2.0 - row - 0.5) * CELL_SIZE
    return x, y


def get_free_cells() -> List[Tuple[float, float]]:
    """Return world (x, y) center coordinates of all corridor cells inside the maze."""
    layout = get_maze_layout()
    return [
        _cell_center_world(r, c, layout)
        for r in range(layout.rows)
        for c in range(layout.cols)
    ]


def get_entrance_point() -> Tuple[float, float]:
    """Return world (x, y) at the entrance opening detected from maze_image.webp."""
    layout = get_maze_layout()
    return _cell_center_world(layout.entrance_cell[0], layout.entrance_cell[1], layout)


def get_exit_point() -> Tuple[float, float]:
    """Return world (x, y) at the exit opening detected from maze_image.webp."""
    layout = get_maze_layout()
    return _cell_center_world(layout.exit_cell[0], layout.exit_cell[1], layout)


def _add_wall_material(visual_el: ET.Element, texture_uri: Optional[str]) -> None:
    mat = ET.SubElement(visual_el, "material")
    if texture_uri:
        ET.SubElement(mat, "ambient").text = "0.80 0.80 0.80 1"
        ET.SubElement(mat, "diffuse").text = "1.0 1.0 1.0 1"
        ET.SubElement(mat, "specular").text = "0.10 0.10 0.10 1"
        pbr = ET.SubElement(mat, "pbr")
        metal = ET.SubElement(pbr, "metal")
        ET.SubElement(metal, "albedo_map").text = texture_uri
        ET.SubElement(metal, "roughness").text = "0.88"
        ET.SubElement(metal, "metalness").text = "0.0"
    else:
        ET.SubElement(mat, "ambient").text = "0.45 0.18 0.12 1"
        ET.SubElement(mat, "diffuse").text = "0.60 0.24 0.16 1"
        ET.SubElement(mat, "specular").text = "0.10 0.10 0.10 1"


def _add_stitched_box(
    link_el: ET.Element,
    name: str,
    cx: float,
    cy: float,
    size_x: float,
    size_y: float,
    texture_uri: Optional[str],
) -> None:
    """Add one flush stitched brick box (panel or corner post)."""
    cz = WALL_HEIGHT / 2.0
    pose_txt = f"{cx:.4f} {cy:.4f} {cz:.4f} 0 0 0"
    size_txt = f"{size_x:.4f} {size_y:.4f} {WALL_HEIGHT:.4f}"

    col_el = ET.SubElement(link_el, "collision", name=f"{name}_col")
    ET.SubElement(col_el, "pose").text = pose_txt
    ET.SubElement(ET.SubElement(ET.SubElement(col_el, "geometry"), "box"), "size").text = size_txt

    vis_el = ET.SubElement(link_el, "visual", name=f"{name}_vis")
    ET.SubElement(vis_el, "pose").text = pose_txt
    ET.SubElement(ET.SubElement(ET.SubElement(vis_el, "geometry"), "box"), "size").text = size_txt
    _add_wall_material(vis_el, texture_uri)


def generate_maze_sdf(
    output_path: Union[Path, str] = DEFAULT_WORLD_PATH,
    maze_image: Optional[Path] = None,
    profile=None,
) -> Path:
    """Build (or reuse cached) 286-wall maze_world.sdf with centered top-down camera."""
    from script import optimize

    prof = profile or optimize.get_profile("balanced")
    out_path = Path(output_path)
    img_path = Path(maze_image) if maze_image is not None else MAZE_IMAGE_PATH

    cache_key = optimize.compute_maze_cache_key(
        maze_image=img_path,
        texture_path=WALL_TEXTURE_PATH,
        cell_size=CELL_SIZE,
        wall_thickness=WALL_THICKNESS,
        wall_height=WALL_HEIGHT,
        profile=prof,
    )
    if optimize.is_maze_cache_valid(out_path, cache_key):
        print(f"[maze_to_gazebo] Cache hit ({prof.name}) -> reusing {out_path}")
        return out_path

    layout = get_maze_layout(image_path=maze_image)
    texture_uri = optimize.prepare_cached_wall_texture(WALL_TEXTURE_PATH, prof.wall_texture_max_px)

    sdf = ET.Element("sdf", version="1.9")
    world = ET.SubElement(sdf, "world", name="maze_world")

    # DART physics configuration
    physics = ET.SubElement(world, "physics", name="dart_physics", type="ignored")
    ET.SubElement(physics, "max_step_size").text = f"{prof.physics_step_size:.4f}"
    ET.SubElement(physics, "real_time_factor").text = "1.0"
    ET.SubElement(physics, "real_time_update_rate").text = str(prof.physics_update_rate)

    # Core Ignition Gazebo 6 world plugins
    for filename, name in (
        ("ignition-gazebo-physics-system", "ignition::gazebo::systems::Physics"),
        ("ignition-gazebo-user-commands-system", "ignition::gazebo::systems::UserCommands"),
        ("ignition-gazebo-scene-broadcaster-system", "ignition::gazebo::systems::SceneBroadcaster"),
    ):
        ET.SubElement(world, "plugin", filename=filename, name=name)

    # Scene & directional sun light
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.55 0.55 0.55 1"
    ET.SubElement(scene, "background").text = "0.78 0.82 0.88 1"
    ET.SubElement(scene, "shadows").text = "true" if prof.enable_shadows else "false"

    sun = ET.SubElement(world, "light", type="directional", name="sun")
    ET.SubElement(sun, "cast_shadows").text = "true" if prof.enable_shadows else "false"
    ET.SubElement(sun, "pose").text = "0 0 12 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.85 0.85 0.85 1"
    ET.SubElement(sun, "specular").text = "0.2 0.2 0.2 1"
    ET.SubElement(sun, "direction").text = "-0.4 0.2 -0.9"

    # Ground plane
    ground = ET.SubElement(world, "model", name="ground_plane")
    ET.SubElement(ground, "static").text = "true"
    g_link = ET.SubElement(ground, "link", name="ground_link")

    g_col = ET.SubElement(g_link, "collision", name="ground_collision")
    g_cplane = ET.SubElement(ET.SubElement(g_col, "geometry"), "plane")
    ET.SubElement(g_cplane, "normal").text = "0 0 1"
    ET.SubElement(g_cplane, "size").text = "60 60"
    g_ode = ET.SubElement(ET.SubElement(ET.SubElement(g_col, "surface"), "friction"), "ode")
    ET.SubElement(g_ode, "mu").text = "1.0"
    ET.SubElement(g_ode, "mu2").text = "1.0"

    g_vis = ET.SubElement(g_link, "visual", name="ground_visual")
    g_vplane = ET.SubElement(ET.SubElement(g_vis, "geometry"), "plane")
    ET.SubElement(g_vplane, "normal").text = "0 0 1"
    ET.SubElement(g_vplane, "size").text = "60 60"
    g_mat = ET.SubElement(g_vis, "material")
    ET.SubElement(g_mat, "ambient").text = "0.78 0.78 0.80 1"
    ET.SubElement(g_mat, "diffuse").text = "0.82 0.82 0.84 1"
    ET.SubElement(g_mat, "specular").text = "0.05 0.05 0.05 1"

    # Seamlessly stitched modular brick walls + corner posts (all 286 boxes preserved)
    maze_model = ET.SubElement(world, "model", name="maze_walls")
    ET.SubElement(maze_model, "static").text = "true"
    wall_link = ET.SubElement(maze_model, "link", name="walls_link")

    panel_len = CELL_SIZE - WALL_THICKNESS
    active_joints: Set[Tuple[int, int]] = set()

    for idx, (r_line, c_idx) in enumerate(layout.h_walls):
        cx = (c_idx - layout.cols / 2.0 + 0.5) * CELL_SIZE
        cy = (layout.rows / 2.0 - r_line) * CELL_SIZE
        _add_stitched_box(wall_link, f"h_wall_{idx}", cx, cy, panel_len, WALL_THICKNESS, texture_uri)
        active_joints.add((r_line, c_idx))
        active_joints.add((r_line, c_idx + 1))

    for idx, (r_idx, c_line) in enumerate(layout.v_walls):
        cx = (c_line - layout.cols / 2.0) * CELL_SIZE
        cy = (layout.rows / 2.0 - r_idx - 0.5) * CELL_SIZE
        _add_stitched_box(wall_link, f"v_wall_{idx}", cx, cy, WALL_THICKNESS, panel_len, texture_uri)
        active_joints.add((r_idx, c_line))
        active_joints.add((r_idx + 1, c_line))

    for idx, (r_line, c_line) in enumerate(sorted(active_joints)):
        px = (c_line - layout.cols / 2.0) * CELL_SIZE
        py = (layout.rows / 2.0 - r_line) * CELL_SIZE
        _add_stitched_box(wall_link, f"post_{idx}", px, py, WALL_THICKNESS, WALL_THICKNESS, texture_uri)

    ET.indent(sdf, space="  ")
    ET.ElementTree(sdf).write(out_path, encoding="utf-8", xml_declaration=True)

    # Inject Ignition Gazebo 6 Sensors (Ogre2) and IMU plugins via sensor.py
    sensor.ensure_world_sensor_plugins(out_path)

    # Inject centered top-down camera & apply shadow/physics optimizations via optimize.py
    cam_z = optimize.inject_overhead_camera_and_optimize_world(
        world_sdf_path=out_path,
        rows=layout.rows,
        cols=layout.cols,
        cell_size=CELL_SIZE,
        wall_thickness=WALL_THICKNESS,
        wall_height=WALL_HEIGHT,
        profile=prof,
    )
    optimize.save_maze_cache(out_path, cache_key, layout.rows, layout.cols, cam_z)

    total_panels = len(layout.h_walls) + len(layout.v_walls)
    print(
        f"[maze_to_gazebo] Built {layout.rows}x{layout.cols} maze "
        f"({total_panels} panels + {len(active_joints)} posts, top cam Z={cam_z:.2f}m) -> {out_path}"
    )
    return out_path


if __name__ == "__main__":
    generate_maze_sdf()
#!/usr/bin/env python3
"""Spatial memory for DDMR: grid cell history, 3-way junctions, dead ends, and ball registry."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from script.Gazebo import maze_to_gazebo

Cell = Tuple[int, int]
BASE_DIR = Path(__file__).resolve().parents[2]
BALLS_CACHE_FILE = BASE_DIR / ".cache" / "balls.json"


@dataclass
class BallRecord:
    name: str
    x: float
    y: float
    cell: Cell


@dataclass
class JunctionState:
    cell: Cell
    tried_neighbors: Set[Cell] = field(default_factory=set)
    exhausted_neighbors: Set[Cell] = field(default_factory=set)


class MazeMemory:
    """Stores visited cells, junctions, breadcrumbs, and the locked target ball."""

    def __init__(self) -> None:
        self.layout = maze_to_gazebo.get_maze_layout()
        self.cell_size = maze_to_gazebo.CELL_SIZE

        # Current robot pose in world (odom) frame
        self.robot_x: float = 0.0
        self.robot_y: float = 0.0
        self.robot_yaw: float = 0.0
        self.has_odom: bool = False

        # Spatial graph memory
        self.visited: Set[Cell] = set()
        self.visit_counts: Dict[Cell, int] = {}
        self.dead_ends: Set[Cell] = set()
        self.junctions: Dict[Cell, JunctionState] = {}
        self.breadcrumbs: List[Cell] = []

        # Ball & mission memory
        self.balls: List[BallRecord] = []
        self.target_ball: Optional[BallRecord] = None
        self.ball_captured: bool = False
        self.load_spawned_balls()

    def cell_to_world(self, cell: Cell) -> Tuple[float, float]:
        r, c = cell
        x = (c - self.layout.cols / 2.0 + 0.5) * self.cell_size
        y = (self.layout.rows / 2.0 - r - 0.5) * self.cell_size
        return x, y

    def world_to_cell(self, x: float, y: float) -> Cell:
        c = int(round(x / self.cell_size + self.layout.cols / 2.0 - 0.5))
        r = int(round(self.layout.rows / 2.0 - 0.5 - y / self.cell_size))
        r = max(0, min(self.layout.rows - 1, r))
        c = max(0, min(self.layout.cols - 1, c))
        return (r, c)

    def load_spawned_balls(self) -> List[BallRecord]:
        """Load the 5 ball coordinates saved by ball_spawner.py."""
        self.balls.clear()
        if not BALLS_CACHE_FILE.exists():
            return self.balls
        try:
            raw = json.loads(BALLS_CACHE_FILE.read_text(encoding="utf-8"))
            for item in raw:
                bx, by = float(item["x"]), float(item["y"])
                self.balls.append(
                    BallRecord(
                        name=str(item["name"]),
                        x=bx,
                        y=by,
                        cell=self.world_to_cell(bx, by),
                    )
                )
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass
        return self.balls

    def update_pose(self, x: float, y: float, qx: float, qy: float, qz: float, qw: float) -> Cell:
        """Update robot pose from /odom and record the current grid cell."""
        self.robot_x = x
        self.robot_y = y
        self.robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        self.has_odom = True

        cell = self.world_to_cell(x, y)
        if cell not in self.visited:
            self.visited.add(cell)
        self.visit_counts[cell] = self.visit_counts.get(cell, 0) + 1

        if not self.breadcrumbs or self.breadcrumbs[-1] != cell:
            self.breadcrumbs.append(cell)
        return cell

    def current_cell(self) -> Cell:
        return self.world_to_cell(self.robot_x, self.robot_y)

    def register_junction(self, cell: Cell) -> JunctionState:
        if cell not in self.junctions:
            self.junctions[cell] = JunctionState(cell=cell)
        return self.junctions[cell]

    def mark_branch_tried(self, junction_cell: Cell, neighbor: Cell) -> None:
        state = self.register_junction(junction_cell)
        state.tried_neighbors.add(neighbor)

    def mark_dead_end(self, cell: Cell) -> None:
        self.dead_ends.add(cell)

    def lock_target_ball(self, ball: BallRecord) -> None:
        if self.target_ball is None:
            self.target_ball = ball
#!/usr/bin/env python3
"""Sensor-free maze planner: corridor graph, BFS shortest paths, closest-ball picker & DFS."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from script.Controller.memory import BallRecord, Cell, MazeMemory


class MazePlanner:
    """Computes guaranteed wall-free cell-to-cell paths directly from the parsed maze layout."""

    def __init__(self, memory: MazeMemory) -> None:
        self.memory = memory
        self.layout = memory.layout
        self.adj: Dict[Cell, List[Cell]] = self._build_adjacency_graph()

    def _build_adjacency_graph(self) -> Dict[Cell, List[Cell]]:
        h_set = set(self.layout.h_walls)
        v_set = set(self.layout.v_walls)
        rows, cols = self.layout.rows, self.layout.cols
        adj: Dict[Cell, List[Cell]] = {}

        for r in range(rows):
            for c in range(cols):
                neighbors: List[Cell] = []
                # North: (r - 1, c) blocked by h_wall (r, c)
                if r > 0 and (r, c) not in h_set:
                    neighbors.append((r - 1, c))
                # South: (r + 1, c) blocked by h_wall (r + 1, c)
                if r + 1 < rows and (r + 1, c) not in h_set:
                    neighbors.append((r + 1, c))
                # West: (r, c - 1) blocked by v_wall (r, c)
                if c > 0 and (r, c) not in v_set:
                    neighbors.append((r, c - 1))
                # East: (r, c + 1) blocked by v_wall (r, c + 1)
                if c + 1 < cols and (r, c + 1) not in v_set:
                    neighbors.append((r, c + 1))
                adj[(r, c)] = neighbors
        return adj

    def neighbors(self, cell: Cell) -> List[Cell]:
        return self.adj.get(cell, [])

    def is_junction(self, cell: Cell) -> bool:
        """Return True if the cell is a 3-way (T) or 4-way intersection."""
        return len(self.neighbors(cell)) >= 3

    def is_dead_end(self, cell: Cell) -> bool:
        return len(self.neighbors(cell)) <= 1

    def find_path(self, start: Cell, goal: Cell) -> List[Cell]:
        """Breadth-First Search shortest wall-free cell sequence from start to goal."""
        if start == goal:
            return [start]

        queue: deque[Cell] = deque([start])
        parent: Dict[Cell, Optional[Cell]] = {start: None}

        while queue:
            cur = queue.popleft()
            if cur == goal:
                break
            for nxt in self.neighbors(cur):
                if nxt not in parent:
                    parent[nxt] = cur
                    queue.append(nxt)

        if goal not in parent:
            return [start]

        path: List[Cell] = []
        node: Optional[Cell] = goal
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
        return path

    def select_closest_ball(self, start_cell: Cell) -> Tuple[Optional[BallRecord], List[Cell]]:
        """Pick the ball with the shortest true corridor path from start_cell."""
        if not self.memory.balls:
            self.memory.load_spawned_balls()

        best_ball: Optional[BallRecord] = None
        best_path: List[Cell] = []

        for ball in self.memory.balls:
            path = self.find_path(start_cell, ball.cell)
            if len(path) >= 1 and (best_ball is None or len(path) < len(best_path)):
                best_ball = ball
                best_path = path

        return best_ball, best_path

    def plan_to_exit(self, start_cell: Cell) -> List[Cell]:
        """Compute shortest corridor path from current cell to the maze finish line."""
        return self.find_path(start_cell, self.layout.exit_cell)

    def next_dfs_step(self, current: Cell, dfs_stack: List[Cell]) -> Optional[Cell]:
        """Optional 3-way junction brute-force + dead-end backtracking step."""
        nbrs = self.neighbors(current)
        if self.is_junction(current):
            j_state = self.memory.register_junction(current)
            untried = [n for n in nbrs if n not in j_state.tried_neighbors and n not in self.memory.visited]
            if untried:
                nxt = untried[0]
                self.memory.mark_branch_tried(current, nxt)
                dfs_stack.append(current)
                return nxt
        else:
            unvisited = [n for n in nbrs if n not in self.memory.visited]
            if unvisited:
                dfs_stack.append(current)
                return unvisited[0]

        # Dead end or all branches exhausted -> turn back along breadcrumb stack
        if self.is_dead_end(current):
            self.memory.mark_dead_end(current)
        if dfs_stack:
            return dfs_stack.pop()
        return None
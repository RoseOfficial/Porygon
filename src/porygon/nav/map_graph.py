"""Map connectivity graph and A* pathfinding.

Provides navigation intelligence for the NavigateOption and HealOption:
- A* pathfinding between maps
- Potential-based reward shaping (Ng et al. 1999)
- Navigation encoding vectors

Adapted from KantoRL navigator.py (algorithm only).
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Any

import numpy as np

_DATA_DIR = Path(__file__).parent.parent / "data"

# Cache for loaded data
_graph_cache: dict[str, Any] | None = None
_map_positions: dict[int, tuple[int, int]] | None = None


def _load_graph() -> dict[str, Any]:
    """Load map graph data (lazy, cached)."""
    global _graph_cache
    if _graph_cache is None:
        with open(_DATA_DIR / "map_graph.json") as f:
            _graph_cache = json.load(f)
    return _graph_cache


def _load_map_positions() -> dict[int, tuple[int, int]]:
    """Load map positions for A* heuristic (lazy, cached)."""
    global _map_positions
    if _map_positions is None:
        with open(_DATA_DIR / "map_data.json") as f:
            data = json.load(f)
        _map_positions = {}
        for map_id_str, info in data.items():
            _map_positions[int(map_id_str)] = (info["x"], info["y"])
    return _map_positions


def get_adjacency() -> dict[int, list[int]]:
    """Build adjacency list from map graph edges."""
    graph = _load_graph()
    adj: dict[int, list[int]] = {}
    for edge in graph["edges"]:
        src, dst = edge["from"], edge["to"]
        # Skip edges requiring HMs we might not have yet
        # (for now, include all edges; HM gating can be added later)
        adj.setdefault(src, []).append(dst)
        if not edge.get("one_way", False):
            adj.setdefault(dst, []).append(src)
    return adj


def get_pokecenter_maps() -> dict[int, int]:
    """Return mapping of city_map_id -> pokecenter_map_id."""
    graph = _load_graph()
    result: dict[int, int] = {}
    for _key, info in graph.get("pokemon_centers", {}).items():
        result[info["city_map"]] = info["map_id"]
    return result


def get_gym_maps() -> dict[int, int]:
    """Return mapping of badge_index -> gym_map_id."""
    graph = _load_graph()
    result: dict[int, int] = {}
    for key, info in graph.get("gyms", {}).items():
        result[int(key)] = info["map_id"]
    return result


def astar(start: int, goal: int) -> list[int]:
    """A* pathfinding on the map graph.

    Returns list of map IDs from start to goal (inclusive).
    Returns empty list if no path exists.
    """
    if start == goal:
        return [start]

    adj = get_adjacency()
    positions = _load_map_positions()
    goal_pos = positions.get(goal, (0, 0))

    def heuristic(map_id: int) -> float:
        pos = positions.get(map_id, (0, 0))
        return abs(pos[0] - goal_pos[0]) + abs(pos[1] - goal_pos[1])

    # Standard A*
    counter = 0
    open_set: list[tuple[float, int, int]] = [(heuristic(start), counter, start)]
    came_from: dict[int, int] = {}
    g_score: dict[int, float] = {start: 0.0}

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path))

        for neighbor in adj.get(current, []):
            tentative = g_score[current] + 1.0
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                counter += 1
                heapq.heappush(open_set, (tentative + heuristic(neighbor), counter, neighbor))

    return []  # No path found


def map_distance(start: int, goal: int) -> int:
    """Number of map hops from start to goal (A* distance)."""
    path = astar(start, goal)
    if not path:
        return 999  # Unreachable
    return len(path) - 1


class Navigator:
    """Navigation intelligence for directing movement between maps.

    Provides:
    - Path planning via A* on map graph
    - Potential-based reward shaping
    - Navigation encoding for sub-policy observations
    """

    def __init__(self, gamma: float = 0.995) -> None:
        self.gamma = gamma
        self._target_map: int = -1
        self._path: list[int] = []
        self._path_cache: dict[tuple[int, int], list[int]] = {}

    def set_target(self, target_map: int) -> None:
        """Set navigation target. Resets path cache."""
        self._target_map = target_map
        self._path_cache.clear()

    @property
    def target_map(self) -> int:
        return self._target_map

    def get_path(self, from_map: int) -> list[int]:
        """Get path from current map to target (cached per session)."""
        key = (from_map, self._target_map)
        if key not in self._path_cache:
            self._path_cache[key] = astar(from_map, self._target_map)
        return self._path_cache[key]

    def _potential(self, map_id: int) -> float:
        """Potential function phi(s) = -distance_to_goal.

        Higher potential = closer to goal (better state).
        """
        dist = map_distance(map_id, self._target_map)
        return -float(dist)

    def get_reward_shaping(
        self,
        prev_map: int,
        curr_map: int,
    ) -> float:
        """Potential-based reward shaping: F = gamma * phi(s') - phi(s).

        Guaranteed to preserve optimal policy (Ng et al. 1999).
        """
        if self._target_map < 0:
            return 0.0
        curr_potential = self._potential(curr_map)
        prev_potential = self._potential(prev_map)
        return self.gamma * curr_potential - prev_potential

    def get_nav_encoding(self, map_id: int, x: int, y: int) -> np.ndarray:
        """Build navigation hint vector for sub-policy observations.

        8-dim vector:
        [0-3]: One-hot direction to next waypoint (N/S/E/W)
        [4]: Normalized distance (map hops / 10)
        [5]: Maps remaining / 10
        [6]: At-goal flag
        [7]: Has-path flag
        """
        encoding = np.zeros(8, dtype=np.float32)

        if self._target_map < 0:
            return encoding

        path = self.get_path(map_id)
        if not path:
            return encoding

        encoding[7] = 1.0  # has path

        if map_id == self._target_map:
            encoding[6] = 1.0  # at goal
            return encoding

        # Distance info
        remaining = len(path) - 1
        encoding[5] = min(remaining / 10.0, 1.0)
        encoding[4] = min(remaining / 10.0, 1.0)

        # Direction to next waypoint
        if len(path) >= 2:
            positions = _load_map_positions()
            curr_pos = positions.get(map_id, (0, 0))
            next_pos = positions.get(path[1], (0, 0))
            dx = next_pos[0] - curr_pos[0]
            dy = next_pos[1] - curr_pos[1]

            if abs(dy) >= abs(dx):
                if dy < 0:
                    encoding[0] = 1.0  # North
                else:
                    encoding[1] = 1.0  # South
            else:
                if dx > 0:
                    encoding[2] = 1.0  # East
                else:
                    encoding[3] = 1.0  # West

        return encoding

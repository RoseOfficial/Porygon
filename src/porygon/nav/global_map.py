"""Local-to-global coordinate conversion and exploration tracking.

Converts per-map local coordinates to a global Kanto coordinate system
for the exploration bitmap used by the meta-controller.

Adapted from KantoRL global_map.py (pattern only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_DATA_DIR = Path(__file__).parent.parent / "data"

# Global map dimensions in tiles
GLOBAL_MAP_WIDTH = 444
GLOBAL_MAP_HEIGHT = 436

# Cache
_map_data: dict[str, Any] | None = None


def _load_map_data() -> dict[str, Any]:
    """Load map data (lazy, cached)."""
    global _map_data
    if _map_data is None:
        with open(_DATA_DIR / "map_data.json") as f:
            _map_data = json.load(f)
    return _map_data


def local_to_global(map_id: int, x: int, y: int) -> tuple[int, int]:
    """Convert local map coordinates to global Kanto coordinates.

    Indoor maps (x=0, y=0 in map_data) return (0, 0).
    """
    data = _load_map_data()
    info = data.get(str(map_id))
    if info is None:
        return 0, 0
    return info["x"] + x, info["y"] + y


def get_map_name(map_id: int) -> str:
    """Get human-readable map name."""
    data = _load_map_data()
    info = data.get(str(map_id))
    if info is None:
        return f"Unknown ({map_id})"
    return info["name"]


def is_outdoor_map(map_id: int) -> bool:
    """Check if map is an outdoor (overworld) map."""
    data = _load_map_data()
    info = data.get(str(map_id))
    if info is None:
        return False
    return info.get("outdoor", False)


class ExplorationMap:
    """Tracks visited global coordinates on a downscaled bitmap.

    Used by the meta-controller to observe exploration progress.
    The bitmap is 48x48, covering the full 444x436 Kanto map.
    """

    def __init__(self, shape: tuple[int, int] = (48, 48)) -> None:
        self.shape = shape
        self._map = np.zeros(shape, dtype=np.float32)
        self._scale_x = GLOBAL_MAP_WIDTH / shape[1]
        self._scale_y = GLOBAL_MAP_HEIGHT / shape[0]
        self._visited_coords: set[tuple[int, int]] = set()

    def update(self, map_id: int, local_x: int, local_y: int) -> bool:
        """Record a visited position. Returns True if this is a new coordinate."""
        if not is_outdoor_map(map_id):
            return False  # Skip indoor maps
        gx, gy = local_to_global(map_id, local_x, local_y)
        if gx == 0 and gy == 0:
            return False  # Unknown map

        # Downscale to bitmap coordinates
        bx = min(int(gx / self._scale_x), self.shape[1] - 1)
        by = min(int(gy / self._scale_y), self.shape[0] - 1)

        coord = (bx, by)
        if coord in self._visited_coords:
            return False

        self._visited_coords.add(coord)
        self._map[by, bx] = 1.0
        return True

    @property
    def bitmap(self) -> np.ndarray:
        """Return the exploration bitmap."""
        return self._map

    @property
    def unique_coords(self) -> int:
        """Number of unique coordinates visited."""
        return len(self._visited_coords)

    def reset(self) -> None:
        """Reset exploration state."""
        self._map.fill(0)
        self._visited_coords.clear()

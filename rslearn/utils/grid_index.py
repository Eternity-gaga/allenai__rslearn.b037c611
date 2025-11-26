"""GridIndex spatial index implementation."""

import math
from collections.abc import Callable
from typing import Any

from rslearn.utils.spatial_index import SpatialIndex


class GridIndex(SpatialIndex):
    """An index of temporal geometries using a grid.

    Each cell in the grid contains a list of geometries that intersect it.
    """

    def __init__(self, size: float) -> None:
        """Initialize a new GridIndex.

        Args:
            size: the size of the grid cells
        """
        self.cell_size = size
        self.grid = {}  # Maps (x_cell, y_cell) to list of objects

    def insert(self, box: tuple[float, float, float, float], data: Any) -> None:
        """Insert a box into the index.

        Args:
            box: the bounding box of this item (minx, miny, maxx, maxy)
            data: arbitrary object
        """
        def add_to_cell(cell: tuple[int, int]) -> None:
            if cell not in self.grid:
                self.grid[cell] = []
            self.grid[cell].append(data)

        self._each_cell(box, add_to_cell)

    def _each_cell(self, box: tuple[float, float, float, float], f:
        Callable[[tuple[int, int]], None]) -> None:
        """Call f for each cell intersecting a box.

        Args:
            box: the box (minx, miny, maxx, maxy)
            f: function to call for each cell
        """
        minx, miny, maxx, maxy = box
        min_cell_x = math.floor(minx / self.cell_size)
        max_cell_x = math.floor(maxx / self.cell_size)
        min_cell_y = math.floor(miny / self.cell_size)
        max_cell_y = math.floor(maxy / self.cell_size)

        for x in range(min_cell_x, max_cell_x + 1):
            for y in range(min_cell_y, max_cell_y + 1):
                f((x, y))

    def query(self, box: tuple[float, float, float, float]) -> list[Any]:
        """Query the index for objects intersecting a box.

        Args:
            box: the bounding box query (minx, miny, maxx, maxy)

        Returns:
            a list of objects in the index intersecting the box
        """
        result = []
        seen = set()

        def add_unique(cell: tuple[int, int]) -> None:
            if cell in self.grid:
                for obj in self.grid[cell]:
                    if id(obj) not in seen:
                        seen.add(id(obj))
                        result.append(obj)

        self._each_cell(box, add_unique)
        return result

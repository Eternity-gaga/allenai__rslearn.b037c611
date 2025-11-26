"""Contains a SpatialIndex implementation that uses an sqlite database.

# TODO: This is not yet complete decide to either complete it or remove this file.
"""

# Ignoring Mypy until we determine if we want to keep this file.
# mypy: ignore-errors

import json
import sqlite3
from typing import Any

from rslearn.utils.geometry import STGeometry
from rslearn.utils.spatial_index import SpatialIndex


class SqliteIndex(SpatialIndex):
    """An index of spatiotemporal geometries backed by an sqlite database.

    We do not use geospatial extensions. Actually, it looks like this is only partially
    implemented so we should either complete it or remove this file.
    """

    def __init__(self, fname: str):
        """Initialize a new SqliteIndex.

        The index is persisted on disk, and any pre-existing objects in the index will
        be restored.

        Args:
            fname: the filename to store the sqlite3 database
        """
        self.conn = sqlite3.connect(fname)
        self.cursor = self.conn.cursor()
        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS geometries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                min_x REAL,
                min_y REAL,
                max_x REAL,
                max_y REAL,
                min_t REAL,
                max_t REAL,
                data TEXT
            )
        """)
        self.conn.commit()

    def insert(self, geometry: STGeometry, data: Any) -> None:
        """Insert a geometry into the index.

        Args:
            geometry: the :class:`STGeometry` specifying the extent of the object
            data: arbitrary JSON-encodable object
        """
        bounds = geometry.bounds()
        self.cursor.execute("""
            INSERT INTO geometries (min_x, min_y, max_x, max_y, min_t, max_t, data)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y,
            bounds.min_t, bounds.max_t, json.dumps(data)
        ))
        self.conn.commit()

    def query(self, geometry: STGeometry) -> list[Any]:
        """Query the index for objects intersecting a geometry.

        Args:
            geometry: the :class:`STGeometry query

        Returns:
            a list of objects in the index intersecting the geometry
        """
        bounds = geometry.bounds()
        self.cursor.execute("""
            SELECT data FROM geometries
            WHERE max_x >= ? AND min_x <= ?
            AND max_y >= ? AND min_y <= ?
            AND max_t >= ? AND min_t <= ?
        """, (
            bounds.min_x, bounds.max_x,
            bounds.min_y, bounds.max_y,
            bounds.min_t, bounds.max_t
        ))
        return [json.loads(row[0]) for row in self.cursor.fetchall()]

    def close(self):
        """Closes the index."""
        self.conn.close()

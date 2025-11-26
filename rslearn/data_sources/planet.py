"""Data source for Planet Labs API."""

import asyncio
import json
import pathlib
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import planet
import shapely
from fsspec.implementations.local import LocalFileSystem
from upath import UPath

from rslearn.config import QueryConfig, RasterLayerConfig
from rslearn.const import WGS84_PROJECTION
from rslearn.data_sources import DataSource, Item
from rslearn.data_sources.utils import match_candidate_items_to_window
from rslearn.tile_stores import TileStoreWithLayer
from rslearn.utils import STGeometry
from rslearn.utils.fsspec import join_upath


class Planet(DataSource):
    """A data source for Planet Labs API.

    The API key should be set via environment variable (PL_API_KEY).
    """

    def __init__(self, config: RasterLayerConfig, item_type_id: str,
        cache_dir: (UPath | None)=None, asset_type_id: str=
        'ortho_analytic_sr', range_filters: dict[str, dict[str, Any]]={},
        use_permission_filter: bool=True, sort_by: (str | None)=None, bands:
        list[str]=['b01', 'b02', 'b03', 'b04']):
        """Initialize a new Planet instance."""
        self.config = config
        self.item_type_id = item_type_id
        self.cache_dir = cache_dir
        self.asset_type_id = asset_type_id
        self.range_filters = range_filters
        self.use_permission_filter = use_permission_filter
        self.sort_by = sort_by
        self.bands = bands

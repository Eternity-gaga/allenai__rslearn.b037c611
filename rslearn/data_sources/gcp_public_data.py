"""Data source for raster data on public Cloud Storage buckets."""

import io
import json
import os
import random
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Generator
from dataclasses import dataclass
from datetime import datetime
from typing import Any, BinaryIO

import dateutil.parser
import rasterio
import shapely
import tqdm
from google.cloud import bigquery, storage
from upath import UPath

from rslearn.config import QueryConfig, RasterLayerConfig
from rslearn.const import WGS84_PROJECTION
from rslearn.data_sources import DataSource, Item
from rslearn.data_sources.raster_source import is_raster_needed
from rslearn.data_sources.utils import match_candidate_items_to_window
from rslearn.log_utils import get_logger
from rslearn.tile_stores import TileStoreWithLayer
from rslearn.utils.fsspec import join_upath, open_atomic
from rslearn.utils.geometry import STGeometry, flatten_shape, split_at_prime_meridian
from rslearn.utils.raster_format import get_raster_projection_and_bounds

from .copernicus import get_harmonize_callback, get_sentinel2_tiles

logger = get_logger(__name__)


# TODO: this is a copy of the Sentinel2Item class in aws_open_data.py
class Sentinel2Item(Item):
    """An item in the Sentinel2 data source."""

    def __init__(
        self, name: str, geometry: STGeometry, blob_prefix: str, cloud_cover: float
    ):
        """Creates a new Sentinel2Item.

        Args:
            name: unique name of the item
            geometry: the spatial and temporal extent of the item
            blob_prefix: blob path prefix for the images
            cloud_cover: cloud cover percentage between 0-100
        """
        super().__init__(name, geometry)
        self.blob_prefix = blob_prefix
        self.cloud_cover = cloud_cover

    def serialize(self) -> dict[str, Any]:
        """Serializes the item to a JSON-encodable dictionary."""
        d = super().serialize()
        d["blob_prefix"] = self.blob_prefix
        d["cloud_cover"] = self.cloud_cover
        return d

    @staticmethod
    def deserialize(d: dict[str, Any]) -> "Sentinel2Item":
        """Deserializes an item from a JSON-decoded dictionary."""
        item = super(Sentinel2Item, Sentinel2Item).deserialize(d)
        return Sentinel2Item(
            name=item.name,
            geometry=item.geometry,
            blob_prefix=d["blob_prefix"],
            cloud_cover=d["cloud_cover"],
        )


class CorruptItemException(Exception):
    """A Sentinel-2 scene is corrupted or otherwise unreadable for a known reason."""

    def __init__(self, message: str) -> None:
        """Create a new CorruptItemException.

        Args:
            message: error message.
        """
        self.message = message


class MissingXMLException(Exception):
    """Exception for when an item's XML file does not exist in GCS.

    Some items that appear in the index on BigQuery, or that have a folder, lack an XML
    file, and so in those cases this exception can be ignored.
    """

    def __init__(self, item_name: str):
        """Create a new MissingXMLException.

        Args:
            item_name: the name of the item (Sentinel-2 scene) that is missing its XML
                file in the GCS bucket.
        """
        self.item_name = item_name


@dataclass
class ParsedProductXML:
    """Result of parsing a Sentinel-2 product XML file."""

    blob_prefix: str
    shp: shapely.Polygon
    start_time: datetime
    cloud_cover: float


class Sentinel2(DataSource):
    """A data source for Sentinel-2 data on Google Cloud Storage.

    Sentinel-2 imagery is available on Google Cloud Storage as part of the Google
    Public Cloud Data Program. The images are added with a 1-2 day latency after
    becoming available on Copernicus.

    See https://cloud.google.com/storage/docs/public-datasets/sentinel-2 for details.

    The bucket is public and free so no credentials are needed.
    """
    BUCKET_NAME = 'gcp-public-data-sentinel-2'
    TABLE_NAME = (
        'bigquery-public-data.cloud_storage_geo_index.sentinel_2_index')
    BANDS = [('B01.jp2', ['B01']), ('B02.jp2', ['B02']), ('B03.jp2', ['B03'
        ]), ('B04.jp2', ['B04']), ('B05.jp2', ['B05']), ('B06.jp2', ['B06']
        ), ('B07.jp2', ['B07']), ('B08.jp2', ['B08']), ('B09.jp2', ['B09']),
        ('B10.jp2', ['B10']), ('B11.jp2', ['B11']), ('B12.jp2', ['B12']), (
        'B8A.jp2', ['B8A']), ('TCI.jp2', ['R', 'G', 'B'])]
    VALID_PRODUCT_PREFIXES = ['S2A_MSIL1C', 'S2B_MSIL1C', 'S2C_MSIL1C']
    METADATA_FILENAME = 'MTD_MSIL1C.xml'

    def __init__(self, config: RasterLayerConfig, index_cache_dir: UPath,
        sort_by: (str | None)=None, use_rtree_index: bool=True, harmonize:
        bool=False, rtree_time_range: (tuple[datetime, datetime] | None)=
        None, rtree_cache_dir: (UPath | None)=None):
        """Initialize a new Sentinel2 instance.

        Args:
            config: the LayerConfig of the layer containing this data source.
            index_cache_dir: local directory to cache the index contents, as well as
                individual product metadata files.
            sort_by: can be "cloud_cover", default arbitrary order; only has effect for
                SpaceMode.WITHIN.
            use_rtree_index: whether to create an rtree index to enable faster lookups
                (default true). Note that the rtree is populated from a BigQuery table
                where Google maintains an index, and this requires GCP credentials to
                query; additionally, rtree creation can take several minutes/hours. Use
                use_rtree_index=False to avoid the need for credentials.
            harmonize: harmonize pixel values across different processing baselines,
                see https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
            rtree_time_range: only populate the rtree index with scenes within this
                time range. Restricting to a few months significantly speeds up rtree
                creation time.
            rtree_cache_dir: by default, if use_rtree_index is enabled, the rtree is
                stored in index_cache_dir (where product XML files are also stored). If
                rtree_cache_dir is set, then the rtree is stored here instead (so
                index_cache_dir is only used to cache product XML files).
        """
        super().__init__(config)
        self.index_cache_dir = index_cache_dir
        self.sort_by = sort_by
        self.use_rtree_index = use_rtree_index
        self.harmonize = harmonize
        self.rtree_time_range = rtree_time_range
        self.rtree_cache_dir = rtree_cache_dir or index_cache_dir
        
        # Initialize GCS client
        self.gcs_client = storage.Client.create_anonymous_client()
        
        # Initialize BigQuery client if using rtree index
        self.bq_client = None
        if self.use_rtree_index:
            self.bq_client = bigquery.Client()
            
        # Initialize harmonization callback if needed
        self.harmonize_callback = None
        if self.harmonize:
            self.harmonize_callback = get_harmonize_callback()

"""Classes for writing vector data to a UPath."""

import json
from enum import Enum
from typing import Any

import numpy as np
import shapely
from class_registry import ClassRegistry
from rasterio.crs import CRS
from upath import UPath

from rslearn.config import VectorFormatConfig
from rslearn.const import WGS84_PROJECTION
from rslearn.log_utils import get_logger

from .feature import Feature
from .geometry import PixelBounds, Projection, STGeometry

logger = get_logger(__name__)
VectorFormats = ClassRegistry()


class VectorFormat:
    """An abstract class for writing vector data.

    Implementations of VectorFormat should support reading and writing vector data in
    a UPath. Vector data is a list of GeoJSON-like features.
    """

    def encode_vector(
        self, path: UPath, projection: Projection, features: list[Feature]
    ) -> None:
        """Encodes vector data.

        Args:
            path: the directory to write to
            projection: the projection of the raster data
            features: the vector data
        """
        raise NotImplementedError

    def decode_vector(self, path: UPath, bounds: PixelBounds) -> list[Feature]:
        """Decodes vector data.

        Args:
            path: the directory to read from
            bounds: the bounds of the vector data to read

        Returns:
            the vector data
        """
        raise NotImplementedError


@VectorFormats.register("tile")
class TileVectorFormat(VectorFormat):
    """TileVectorFormat stores data in GeoJSON files corresponding to grid cells.

    A tile size defines the grid size in pixels. One file is created for each grid cell
    containing at least one feature. Features are written to all grid cells that they
    intersect.
    """

    def __init__(self, tile_size: int = 512):
        """Initialize a new TileVectorFormat instance.

        Args:
            tile_size: the tile size (grid size in pixels), default 512
        """
        self.tile_size = tile_size

    def encode_vector(self, path: UPath, projection: Projection, features: list
        [Feature]) ->None:
        """Encodes vector data.

        Args:
            path: the directory to write to
            projection: the projection of the raster data
            features: the vector data
        """
        path.mkdir(parents=True, exist_ok=True)
    
        # Dictionary to store features per tile (key: (col, row))
        tile_features = {}
    
        for feature in features:
            # Convert feature to shapely geometry
            geom = feature.to_projection(projection).to_shapely()
        
            # Get bounds of the geometry
            minx, miny, maxx, maxy = geom.bounds
        
            # Calculate tile range that the geometry intersects
            start_col = int(minx) // self.tile_size
            start_row = int(miny) // self.tile_size
            end_col = int(maxx) // self.tile_size
            end_row = int(maxy) // self.tile_size
        
            # Iterate through all intersecting tiles
            for col in range(start_col, end_col + 1):
                for row in range(start_row, end_row + 1):
                    # Transform geometry to be relative to this tile
                    tile_geom = shapely.transform(
                        geom,
                        lambda array: array - np.array([[col * self.tile_size, row * self.tile_size]])
                    )
                
                    # Convert back to feature with transformed geometry
                    tile_feature = feature.copy()
                    tile_feature.geometry = STGeometry.from_shapely(tile_geom)
                
                    # Add to tile's feature collection
                    if (col, row) not in tile_features:
                        tile_features[(col, row)] = []
                    tile_features[(col, row)].append(tile_feature)
    
        # Write each tile's features to a GeoJSON file
        for (col, row), features in tile_features.items():
            fc = {
                "type": "FeatureCollection",
                "properties": projection.serialize(),
                "features": [f.to_geojson() for f in features]
            }
        
            filename = path / f"{col}_{row}.geojson"
            with filename.open("w") as f:
                json.dump(fc, f)

    def decode_vector(self, path: UPath, bounds: PixelBounds) -> list[Feature]:
        """Decodes vector data.

        Args:
            path: the directory to read from
            bounds: the bounds of the vector data to read

        Returns:
            the vector data
        """
        start_tile = (bounds[0] // self.tile_size, bounds[1] // self.tile_size)
        end_tile = (
            (bounds[2] - 1) // self.tile_size + 1,
            (bounds[3] - 1) // self.tile_size + 1,
        )
        features = []
        for col in range(start_tile[0], end_tile[0]):
            for row in range(start_tile[1], end_tile[1]):
                cur_fname = path / f"{col}_{row}.geojson"
                if not cur_fname.exists():
                    continue
                with cur_fname.open("r") as f:
                    fc = json.load(f)
                if "properties" in fc and "crs" in fc["properties"]:
                    projection = Projection.deserialize(fc["properties"])
                else:
                    projection = WGS84_PROJECTION

                for feat in fc["features"]:
                    shp = shapely.geometry.shape(feat["geometry"])
                    shp = shapely.transform(
                        shp,
                        lambda array: array
                        + np.array([[col * self.tile_size, row * self.tile_size]]),
                    )
                    feat["geometry"] = json.loads(shapely.to_geojson(shp))
                    features.append(Feature.from_geojson(projection, feat))
        return features

    @staticmethod
    def from_config(name: str, config: dict[str, Any]) -> "TileVectorFormat":
        """Create a TileVectorFormat from a config dict.

        Args:
            name: the name of this format
            config: the config dict

        Returns:
            the TileVectorFormat
        """
        return TileVectorFormat(tile_size=config.get("tile_size", 512))


class GeojsonCoordinateMode(Enum):
    """The projection to use when writing GeoJSON file."""

    # Write the features as is.
    PIXEL = "pixel"

    # Write the features in CRS coordinates (i.e., a projection with x_resolution=1 and
    # y_resolution=1).
    CRS = "crs"

    # Write in WGS84 (longitude, latitude) coordinates.
    WGS84 = "wgs84"


@VectorFormats.register("geojson")
class GeojsonVectorFormat(VectorFormat):
    """A vector format that uses one big GeoJSON."""

    fname = "data.geojson"

    def __init__(
        self, coordinate_mode: GeojsonCoordinateMode = GeojsonCoordinateMode.PIXEL
    ):
        """Create a new GeojsonVectorFormat.

        Args:
            coordinate_mode: the projection to use for coordinates written to the
                GeoJSON files. PIXEL means we write them as is, CRS means we just undo
                the resolution in the Projection so they are in CRS coordinates, and
                WGS84 means we always write longitude/latitude. When using PIXEL, the
                GeoJSON will not be readable by GIS tools since it relies on a custom
                encoding.
        """
        self.coordinate_mode = coordinate_mode

    def encode_to_file(
        self, fname: UPath, projection: Projection, features: list[Feature]
    ) -> None:
        """Encode vector data to a specific file.

        Args:
            fname: the file to write to
            projection: the projection of the raster data
            features: the vector data
        """
        fc: dict[str, Any] = {"type": "FeatureCollection"}

        # Identify target projection and convert features.
        # Also set the target projection in the FeatureCollection.
        # For PIXEL mode, we need to use a custom encoding so the resolution is stored.
        output_projection: Projection
        if self.coordinate_mode == GeojsonCoordinateMode.PIXEL:
            output_projection = projection
            fc["properties"] = projection.serialize()
        else:
            if self.coordinate_mode == GeojsonCoordinateMode.CRS:
                output_projection = Projection(projection.crs, 1, 1)
            elif self.coordinate_mode == GeojsonCoordinateMode.WGS84:
                output_projection = WGS84_PROJECTION

            fc["crs"] = {
                "type": "name",
                "properties": {
                    "name": output_projection.crs.to_wkt(),
                },
            }

        fc["features"] = []
        for feat in features:
            feat = feat.to_projection(output_projection)
            fc["features"].append(feat.to_geojson())

        logger.debug(
            "writing features to %s with coordinate mode %s",
            fname,
            self.coordinate_mode,
        )
        with fname.open("w") as f:
            json.dump(fc, f)

    def encode_vector(
        self, path: UPath, projection: Projection, features: list[Feature]
    ) -> None:
        """Encodes vector data.

        Args:
            path: the directory to write to
            projection: the projection of the raster data
            features: the vector data
        """
        path.mkdir(parents=True, exist_ok=True)
        self.encode_to_file(path / self.fname, projection, features)

    def decode_from_file(self, fname: UPath) -> list[Feature]:
        """Decodes vector data from a filename.

        Args:
            fname: the filename to read.

        Returns:
            the vector data
        """
        with fname.open("r") as f:
            fc = json.load(f)

        # Detect the projection that the features are stored under.
        if "properties" in fc and "crs" in fc["properties"]:
            # Means it uses our custom Projection encoding.
            projection = Projection.deserialize(fc["properties"])
        elif "crs" in fc:
            # Means it uses standard GeoJSON CRS encoding.
            crs = CRS.from_string(fc["crs"]["properties"]["name"])
            projection = Projection(crs, 1, 1)
        else:
            # Otherwise it should be WGS84 (GeoJSONs created in rslearn should include
            # the "crs" attribute, but maybe it was created externally).
            projection = WGS84_PROJECTION

        return [Feature.from_geojson(projection, feat) for feat in fc["features"]]

    def decode_vector(self, path: UPath, bounds: PixelBounds) -> list[Feature]:
        """Decodes vector data.

        Args:
            path: the directory to read from
            bounds: the bounds of the vector data to read

        Returns:
            the vector data
        """
        return self.decode_from_file(path / self.fname)

    @staticmethod
    def from_config(name: str, config: dict[str, Any]) -> "GeojsonVectorFormat":
        """Create a GeojsonVectorFormat from a config dict.

        Args:
            name: the name of this format
            config: the config dict

        Returns:
            the GeojsonVectorFormat
        """
        kwargs = {}
        if "coordinate_mode" in config:
            kwargs["coordinate_mode"] = GeojsonCoordinateMode(config["coordinate_mode"])
        return GeojsonVectorFormat(**kwargs)


def load_vector_format(config: VectorFormatConfig) -> VectorFormat:
    """Loads a VectorFormat from a VectorFormatConfig.

    Args:
        config: the VectorFormatConfig configuration object specifying the
            VectorFormat.

    Returns:
        the loaded VectorFormat implementation
    """
    cls = VectorFormats.get_class(config.name)
    return cls.from_config(config.name, config.config_dict)

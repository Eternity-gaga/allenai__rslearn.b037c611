"""Functions to add windows to an rslearn dataset."""

from datetime import datetime

import fiona
import shapely
import shapely.geometry
import tqdm
from rasterio.crs import CRS

from rslearn.const import WGS84_PROJECTION
from rslearn.utils import PixelBounds, Projection, STGeometry, get_utm_ups_crs

from .dataset import Dataset
from .window import Window


def add_windows_from_geometries(
    dataset: Dataset,
    group: str,
    geometries: list[STGeometry],
    projection: Projection,
    name: str | None = None,
    grid_size: int | None = None,
    window_size: int | None = None,
    time_range: tuple[datetime, datetime] | None = None,
    use_utm: bool = False,
) -> list[Window]:
    """Create windows based on a list of STGeometry.

    Args:
        dataset: the dataset to add the windows to.
        group: the group to add the windows to.
        geometries: list of STGeometry.
        projection: the projection of the output windows.
        name: optional name of the output window (or prefix if grid_size is set).
        grid_size: if None (default), create one window corresponding to the box
            (re-projected if needed). Otherwise, create windows corresponding to cells
            of a grid of this grid size, with one window at each cell that intersects
            the specified box.
        window_size: use box only to define center of the window, but make the window
            this size. Only one of grid_size and window_size can be specified.
        time_range: optional time range for the output windows, in case a geometry does
            not have a time range. If not specified, then the output window will not
            have a time range.
        use_utm: override output projection with an appropriate UTM projection

    Returns:
        list of newly created windows
    """
    # Get list of axis-aligned boxes and associated projection to create.
    out_box_list: list[tuple[PixelBounds, Projection]] = []

    # Create window for each computed box.
    windows: list[Window] = []

    return windows


def add_windows_from_box(
    dataset: Dataset,
    group: str,
    box: tuple[float, float, float, float],
    projection: Projection,
    src_projection: Projection | None = None,
    name: str | None = None,
    grid_size: int | None = None,
    window_size: int | None = None,
    time_range: tuple[datetime, datetime] | None = None,
    use_utm: bool = False,
) -> list[Window]:
    """Create windows based on the specified box.

    Args:
        dataset: the dataset to add the windows to.
        group: the group to add the windows to.
        box: an axis-aligned rectangle (x1, y1, x2, y2).
        projection: the projection of the output windows.
        src_projection: the projection of the specified box (defaults to projection)
        name: see add_windows_from_geometries
        grid_size: see add_windows_from_geometries
        window_size: see add_windows_from_geometries
        time_range: see add_windows_from_geometries
        use_utm: see add_windows_from_geometries

    Returns:
        list of newly created windows
    """
    # Get box in target projection (re-projecting if src_projection is set).
    if not src_projection:
        src_projection = projection
    geometry = STGeometry(src_projection, shapely.box(*box), None)

    return add_windows_from_geometries(
        dataset=dataset,
        group=group,
        projection=projection,
        name=name,
        grid_size=grid_size,
        window_size=window_size,
        time_range=time_range,
        use_utm=use_utm,
        geometries=[geometry],
    )


def add_windows_from_file(
    dataset: Dataset,
    group: str,
    fname: str,
    projection: Projection,
    name: str | None = None,
    grid_size: int | None = None,
    window_size: int | None = None,
    time_range: tuple[datetime, datetime] | None = None,
    use_utm: bool = False,
) -> list[Window]:
    """Create windows based on the specified vector file.

    Args:
        dataset: the dataset to add the windows to.
        group: the group to add the windows to.
        fname: vector filename.
        projection: the projection of the output windows.
        name: see add_windows_from_geometries
        grid_size: see add_windows_from_geometries
        window_size: see add_windows_from_geometries
        time_range: see add_windows_from_geometries
        use_utm: see add_windows_from_geometries

    Returns:
        list of newly created windows
    """
    # Create geometries for every feature in the file.
    geometries = []
    with fiona.open(fname) as src:
        for feat in src:
            shp = shapely.geometry.shape(feat.geometry)
            crs = CRS.from_wkt(src.crs_wkt)
            geometries.append(STGeometry(Projection(crs, 1, 1), shp, None))

    return add_windows_from_geometries(
        dataset=dataset,
        group=group,
        projection=projection,
        name=name,
        grid_size=grid_size,
        window_size=window_size,
        time_range=time_range,
        use_utm=use_utm,
        geometries=geometries,
    )

"""GOES-16 ABI band imagery and derived motion winds, in the satellite's own projection."""

import goes2go

# Importing metpy registers the `.metpy` accessor used in `load`.
import metpy  # noqa: F401
import numpy as np
import pandas as pd
import torch
import xarray as xr

from .hrrr import PLATE_CARREE
from .samples import Points, ScalarSample, VelocitySample
from .units import KM, readable_units


def load(date, hours, band, center, side, every=6):
    """Load band imagery and derived motion winds for `hours` hours from `date`.

    Both samples cover a square `side` km wide in the satellite's projection, centered on
    `center` (longitude, latitude), with times in seconds since `date`. The projection is
    foreshortened away from the point below the satellite, so the square covers more
    ground than `side` km.

    The imagery keeps every `every`-th CONUS frame, which are 5 minutes apart, on its 2 km
    pixels: thin it with `imagery.grid_subsample(factor)`. The winds are the DMW vectors
    inside the square at each kept frame time, on scattered points. Only the files of the
    kept frames are downloaded.
    """
    start = pd.Timestamp(date)
    end = start + pd.Timedelta(hours=hours, minutes=5)
    frames = _files(start, end, "ABI-L2-CMIPC", band).iloc[::every]
    seconds = (frames["start"] - start).dt.total_seconds()
    T = _tensor(seconds.values)

    datasets = []
    for file in frames["file"]:
        datasets.append(xr.open_dataset(_download(file)))
    ds = xr.concat(datasets, "t")
    height = ds.goes_imager_projection.perspective_point_height
    ds = ds.assign_coords(x=ds.x * height, y=ds.y * height)
    proj = ds.metpy.parse_cf("CMI").metpy.cartopy_crs
    center_x, center_y = proj.transform_point(*center, PLATE_CARREE)
    half = side * KM / 2
    left = center_x - half
    right = center_x + half
    bottom = center_y - half
    top = center_y + half
    # The y coordinates run from top to bottom.
    ds = ds.sel(x=slice(left, right), y=slice(top, bottom))
    x = _tensor(ds.x.values)
    y = _tensor(ds.y.values)
    points = Points.from_grid(
        T,
        x,
        y,
        time_units="s",
        length_units="m",
        proj=proj,
        origin=start,
    )
    Z = _tensor(ds.CMI.values).reshape(-1)
    imagery = ScalarSample(points, Z, readable_units(ds.CMI.attrs.get("units")))

    # Band 8 has its own wind product.
    product = "ABI-L2-DMWC"
    if band == 8:
        product = "ABI-L2-DMWVC"
    dmw = _files(start, end, product, band)
    TXY_parts = []
    UV_parts = []
    for time, frame_time in zip(T.tolist(), frames["start"]):
        nearest = (dmw["start"] - frame_time).abs().idxmin()
        gap = (dmw.loc[nearest, "start"] - frame_time).total_seconds()
        # Skip frames with no wind file within 5 minutes.
        if abs(gap) > 300:
            continue
        vectors = xr.open_dataset(_download(dmw.loc[nearest, "file"])).dropna("nMeasures")
        # The meteorological direction is where the wind blows from.
        direction = np.deg2rad(vectors.wind_direction.values)
        u = -vectors.wind_speed.values * np.sin(direction)
        v = -vectors.wind_speed.values * np.cos(direction)
        xy, uv = _project_vectors(proj, vectors.lon.values, vectors.lat.values, u, v)
        # Keep the vectors inside the imagery's square.
        inside_x = (xy[:, 0] >= left) & (xy[:, 0] <= right)
        inside_y = (xy[:, 1] >= bottom) & (xy[:, 1] <= top)
        inside = inside_x & inside_y
        xy = xy[inside]
        uv = uv[inside]
        times = np.full(len(xy), time)
        TXY_parts.append(np.column_stack((times, xy)))
        UV_parts.append(uv)
        # Projecting keeps the units, since the projection measures in meters.
        UV_units = readable_units(vectors.wind_speed.attrs.get("units"))
    wind_points = Points(
        _tensor(np.concatenate(TXY_parts)),
        time_units="s",
        length_units="m",
        proj=proj,
        origin=start,
    )
    winds = VelocitySample(wind_points, _tensor(np.concatenate(UV_parts)), UV_units)
    return imagery, winds


def _files(start, end, product, band):
    """List the CONUS `product` files for `band` between `start` and `end`."""
    return goes2go.data.goes_timerange(
        start=start,
        end=end,
        satellite="goes16",
        product=product,
        bands=band,
        return_as="filelist",
        download=False,
        verbose=False,
    )


def _download(file):
    """Download a listed file, unless it is already saved, and return where it is."""
    # The folder where goes2go saves its downloads.
    path = goes2go.config["default"]["save_dir"] / file
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        goes2go.data.fs.get(file, str(path))
    return path


def _project_vectors(proj, lon, lat, u, v):
    """Return the positions in `proj` and the vectors (u, v) as displacements per second there.

    The vectors come in as earth-relative m/s. A model fit on imagery in `proj` estimates
    velocity in the units returned.
    """
    meters_per_degree = 111195.0
    xy = proj.transform_points(PLATE_CARREE, lon, lat)[:, :2]
    # Move every location by one second of wind, then project it again.
    lon_moved = lon + u / (meters_per_degree * np.cos(np.radians(lat)))
    lat_moved = lat + v / meters_per_degree
    xy_moved = proj.transform_points(PLATE_CARREE, lon_moved, lat_moved)[:, :2]
    return xy, xy_moved - xy


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    return torch.tensor(array, dtype=torch.float32)

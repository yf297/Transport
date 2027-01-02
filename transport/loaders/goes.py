"""GOES-16 ABI band imagery and derived motion winds, in the satellite's own projection."""

import goes2go

# Importing metpy registers the `.metpy` accessor used in `load`.
import metpy  # noqa: F401
import numpy as np
import pandas as pd
import torch
import xarray as xr

from ..samples import Points, ScalarSample, VelocitySample
from ..units import KM, readable_units
from . import PLATE_CARREE

# The length of a degree of latitude on a sphere with the Earth's mean radius.
METERS_PER_DEGREE = 111195.0


def load(date, hours, band, center, width, height, every=6):
    """Load band imagery and derived motion winds for `hours` hours from `date`.

    Both samples cover a rectangle `width` km wide and `height` km high in the satellite's
    projection, centered on `center` (longitude, latitude), with times in seconds since
    `date`. The projection is foreshortened away from the point below the satellite, so
    the rectangle covers more ground than its sides say.

    The imagery keeps every `every`-th CONUS frame, which are 5 minutes apart, on its 2 km
    pixels. The winds are the DMW vectors inside the square at each kept frame time, on
    scattered points. Their values are as published, the wind relative to the ground toward
    the east and the north, so they are not velocities in the projection: see
    `ground_velocity` and `projected_velocity`. Only the files of the kept frames are
    downloaded.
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
    # The files give x and y as angles from the satellite, which its height turns into meters.
    satellite_height = ds.goes_imager_projection.perspective_point_height
    ds = ds.assign_coords(x=ds.x * satellite_height, y=ds.y * satellite_height)
    proj = ds.metpy.parse_cf("CMI").metpy.cartopy_crs
    center_x, center_y = proj.transform_point(*center, PLATE_CARREE)
    half_width = width * KM / 2
    half_height = height * KM / 2
    left = center_x - half_width
    right = center_x + half_width
    bottom = center_y - half_height
    top = center_y + half_height
    # The y coordinates run from top to bottom.
    ds = ds.sel(x=slice(left, right), y=slice(top, bottom))
    x = _tensor(ds.x.values)
    y = _tensor(ds.y.values)
    # One row per grid point per time, with x varying fastest.
    grid_T, grid_y, grid_x = torch.meshgrid(T, y, x, indexing="ij")
    TXY = torch.stack((grid_T, grid_x, grid_y), dim=-1).flatten(0, 2)
    points = Points(
        TXY,
        time_units="s",
        length_units="m",
        proj=proj,
        grid=(len(T), len(y), len(x)),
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
    # The units are read from the wind files, which all give the same.
    UV_units = None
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
        xy = proj.transform_points(PLATE_CARREE, vectors.lon.values, vectors.lat.values)[:, :2]
        uv = np.column_stack((u, v))
        # Keep the vectors inside the imagery's square.
        inside_x = (xy[:, 0] >= left) & (xy[:, 0] <= right)
        inside_y = (xy[:, 1] >= bottom) & (xy[:, 1] <= top)
        inside = inside_x & inside_y
        xy = xy[inside]
        uv = uv[inside]
        times = np.full(len(xy), time)
        TXY_parts.append(np.column_stack((times, xy)))
        UV_parts.append(uv)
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


def ground_velocity(velocity):
    """Return a velocity in the satellite's projection as the wind relative to the ground.

    `velocity` holds displacements per second in the projection, as a flow fitted to the
    imagery gives. The result has the same points, and its values are toward the east and
    the north, as the DMW vectors are.
    """
    proj = velocity.points.proj
    XY = velocity.points.XY.double().numpy()
    # Move every point by one second of velocity, and see how far it went on the ground.
    moved = XY + velocity.values.double().numpy()
    start = PLATE_CARREE.transform_points(proj, XY[:, 0], XY[:, 1])[:, :2]
    end = PLATE_CARREE.transform_points(proj, moved[:, 0], moved[:, 1])[:, :2]
    east = (end[:, 0] - start[:, 0]) * METERS_PER_DEGREE * np.cos(np.radians(start[:, 1]))
    north = (end[:, 1] - start[:, 1]) * METERS_PER_DEGREE
    UV = _tensor(np.column_stack((east, north)))
    return velocity.replace(velocity.points, UV)


def projected_velocity(velocity):
    """Return a wind relative to the ground as a velocity in the satellite's projection.

    It is the inverse of `ground_velocity`: `velocity` holds values toward the east and the
    north, as the DMW vectors do, and the result holds displacements per second in the
    projection, which is what arrows on a map of the imagery show.
    """
    proj = velocity.points.proj
    XY = velocity.points.XY.double().numpy()
    UV = velocity.values.double().numpy()
    start = PLATE_CARREE.transform_points(proj, XY[:, 0], XY[:, 1])[:, :2]
    # Move every point by one second of wind on the ground, then project it again.
    longitude = start[:, 0] + UV[:, 0] / (METERS_PER_DEGREE * np.cos(np.radians(start[:, 1])))
    latitude = start[:, 1] + UV[:, 1] / METERS_PER_DEGREE
    moved = proj.transform_points(PLATE_CARREE, longitude, latitude)[:, :2]
    return velocity.replace(velocity.points, _tensor(moved - XY))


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


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    return torch.tensor(array, dtype=torch.float32)

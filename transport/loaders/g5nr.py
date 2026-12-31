"""The GEOS-5 Nature Run via OPeNDAP: water vapor and wind, at any model level."""

import math
import warnings

import cartopy.crs as ccrs
import numpy as np
import pandas as pd
import torch
import xarray as xr

from ..samples import Points, ScalarSample, VelocitySample
from ..units import HOUR, KM, readable_units

# The 7 km products of the run: a 0.0625 degree grid, every 30 minutes, from 2005-05-15
# 21:30 to 2007-06-16 21:00, each variable one collection over the whole run.
_SERVER = "https://opendap.nccs.nasa.gov/dods/OSSE/G5NR/Ganymed/7km/0.0625_deg/inst"
# The radius of the sphere the map is drawn on, in m.
_RADIUS = 6371000.0

PLATE_CARREE = ccrs.PlateCarree()

# The collection of each scalar, and its name in the loaded dataset.
_SCALARS = {
    "water_vapor": ("QV", "qv"),
}


class Equirectangular(ccrs._RectangularProjection):
    """The equirectangular projection in m, true to scale along the latitude of `center`.

    x is east and y is north of `center` (longitude, latitude), so the run's grid of
    longitudes and latitudes is a regular grid in x and y.
    """

    def __init__(self, center):
        longitude, latitude = center
        params = [
            ("proj", "eqc"),
            ("lon_0", longitude),
            ("lat_0", latitude),
            ("lat_ts", latitude),
        ]
        half_width = math.pi * _RADIUS * math.cos(math.radians(latitude))
        half_height = math.pi * _RADIUS / 2
        globe = ccrs.Globe(semimajor_axis=_RADIUS, semiminor_axis=_RADIUS)
        super().__init__(params, half_width, half_height, globe=globe)

    @property
    def threshold(self):
        """The length, in m, under which Cartopy does not divide a line it draws."""
        return 10 * KM


def load(date, hours, level, center, side, variable="water_vapor"):
    """Load a scalar and the wind at `date` and at every half hour after it for `hours` hours.

    Both samples are on one grid, every point of the run's grid in a square `side` km wide
    centered on `center` (longitude, latitude), in the projection `Equirectangular`. A
    sample is thinned with `grid_subsample(factor)`. `level` is a model level, from 1 at
    the top of the atmosphere to 72 at the surface. `variable` is "water_vapor", the
    specific humidity in grams of water vapor per kilogram of air.

    The wind is in the map's metres per second: along the latitude of `center` it is the
    true wind, and at other latitudes its east component is stretched as the map is.
    """
    collection, dataset_name = _SCALARS[variable]
    n_times = round(2 * hours) + 1
    times = pd.date_range(date, periods=n_times, freq="30min")
    longitude, latitude = center
    # The run's grid points inside the square.
    half_latitude = math.degrees(side * KM / 2 / _RADIUS)
    half_longitude = half_latitude / math.cos(math.radians(latitude))
    box = {
        "lon": slice(longitude - half_longitude, longitude + half_longitude),
        "lat": slice(latitude - half_latitude, latitude + half_latitude),
    }

    fields = {}
    for name in (collection, "U", "V"):
        with warnings.catch_warnings():
            # The run writes the origin of its time axis as year 1, which xarray notes.
            warnings.simplefilter("ignore", xr.SerializationWarning)
            ds = xr.open_dataset(f"{_SERVER}/inst30mn_3d_{name}_Nv", engine="netcdf4")
        # The times of the run are a few microseconds off the half hour. A date outside
        # the run is an error, not the nearest end of it.
        ds = ds.sel(time=times, method="nearest", tolerance=pd.Timedelta("1min"))
        fields[name] = ds.sel(lev=level, **box).load()
    scalar_field = fields[collection][dataset_name]
    u_field = fields["U"]["u"]
    v_field = fields["V"]["v"]

    # The grid is regular in the projection: one row holds every x, and one column every y.
    proj = Equirectangular(center)
    longitudes = scalar_field.lon.values
    latitudes = scalar_field.lat.values
    row = proj.transform_points(PLATE_CARREE, longitudes, np.full_like(longitudes, latitude))
    column = proj.transform_points(PLATE_CARREE, np.full_like(latitudes, longitude), latitudes)
    x = _tensor(row[:, 0])
    y = _tensor(column[:, 1])

    T = torch.arange(n_times, dtype=torch.float32) * HOUR / 2
    # Times count from `date`, which the points remember.
    points = Points.from_grid(
        T,
        x,
        y,
        time_units="s",
        length_units="m",
        proj=proj,
        origin=pd.Timestamp(date),
    )
    # The files use kg/kg, whose values are too small to read or fit easily.
    Z = 1000 * _tensor(scalar_field.values).reshape(-1)
    # The map stretches east by this factor at each latitude, and so does the wind.
    stretch = math.cos(math.radians(latitude)) / np.cos(np.radians(latitudes))
    u = _tensor(u_field.values * stretch[None, :, None])
    v = _tensor(v_field.values)
    UV = torch.stack((u, v), dim=-1).reshape(-1, 2)
    UV_units = readable_units(u_field.attrs.get("units"))
    scalar = ScalarSample(points, Z, "g/kg")
    wind = VelocitySample(points, UV, UV_units)
    return scalar, wind


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    return torch.tensor(np.ascontiguousarray(array), dtype=torch.float32)

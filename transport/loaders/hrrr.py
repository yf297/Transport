"""HRRR forecasts via Herbie: dew point or water vapor, and wind, at any pressure level."""

import cartopy.crs as ccrs
import herbie
import pandas as pd
import torch
import xarray as xr

from ..samples import Points, ScalarSample, VelocitySample
from ..units import HOUR, KM, readable_units

PLATE_CARREE = ccrs.PlateCarree()
LAMBERT = ccrs.LambertConformal(
    central_longitude=262.5,
    central_latitude=38.5,
    standard_parallels=(38.5, 38.5),
    globe=ccrs.Globe(semimajor_axis=6371229, semiminor_axis=6371229),
)

# The name of each scalar in the HRRR files, and then in the loaded dataset.
_SCALARS = {
    "dewpoint": ("DPT", "dpt"),
    "water_vapor": ("SPFH", "q"),
}


def load(date, analysis, hours, level, center, side, factor=1, variable="dewpoint"):
    """Load a scalar and the wind at `date` and at every hour after it for `hours` hours.

    Every frame is a forecast of one run, the one whose analysis is at `analysis`, a time
    at or before `date`. When the two are the same time, the first frame is the analysis
    itself. Both samples are on one grid, a square `side` km wide centered on
    `center` (longitude, latitude), with every `factor`-th grid point along x and y.
    `level` is in millibars. `variable` is "dewpoint" or "water_vapor", the specific
    humidity in grams of water vapor per kilogram of air.
    """
    file_name, dataset_name = _SCALARS[variable]

    # The pressure-level product holds both scalars and the wind at each level.
    search = f":(?:{file_name}|UGRD|VGRD):{level} mb:"
    run = pd.Timestamp(analysis)
    # The hours from the analysis to the first frame.
    lead = (pd.Timestamp(date) - run) // pd.Timedelta(hours=1)
    if lead < 0:
        raise ValueError(f"The analysis, {analysis}, must be at or before {date}.")
    parts = []
    for frame in range(hours + 1):
        forecast = herbie.Herbie(
            run,
            model="hrrr",
            product="prs",
            fxx=lead + frame,
            verbose=False,
        )
        path = forecast.download(search)
        # Without a choice for time differences, xarray warns on every file.
        part = xr.open_dataset(path, engine="cfgrib", decode_timedelta=True)
        parts.append(part.expand_dims(time=[frame]))
    ds = xr.concat(parts, "time")
    ds = ds.isel(y=slice(None, None, -1))
    xy = LAMBERT.transform_points(PLATE_CARREE, ds.longitude.values - 360, ds.latitude.values)
    ds = ds.assign_coords(x=("x", xy[0, :, 0]), y=("y", xy[:, 0, 1]))

    center_x, center_y = LAMBERT.transform_point(*center, PLATE_CARREE)
    half = side * KM / 2
    # The y coordinates run from top to bottom.
    ds = ds.sel(
        x=slice(center_x - half, center_x + half),
        y=slice(center_y + half, center_y - half),
    )
    ds = ds.isel(x=slice(None, None, factor), y=slice(None, None, factor))

    T = torch.arange(hours + 1, dtype=torch.float32) * HOUR
    x = _tensor(ds.x.values)
    y = _tensor(ds.y.values)
    # Times count from `date`, which the points remember.
    points = Points.from_grid(
        T,
        x,
        y,
        time_units="s",
        length_units="m",
        proj=LAMBERT,
        origin=pd.Timestamp(date),
    )
    Z = _tensor(ds[dataset_name].values).reshape(-1)
    u = _tensor(ds.u.values)
    v = _tensor(ds.v.values)
    UV = torch.stack((u, v), dim=-1).reshape(-1, 2)
    Z_units = readable_units(ds[dataset_name].attrs.get("units"))
    if variable == "water_vapor":
        # The files use kg/kg, whose values are too small to read or fit easily.
        Z = 1000 * Z
        Z_units = "g/kg"
    UV_units = readable_units(ds.u.attrs.get("units"))
    scalar = ScalarSample(points, Z, Z_units)
    wind = VelocitySample(points, UV, UV_units)
    return scalar, wind


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    # Reversing y can leave negative strides, which PyTorch rejects.
    return torch.tensor(array.copy(), dtype=torch.float32)

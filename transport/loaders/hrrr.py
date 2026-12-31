"""HRRR forecasts via Herbie: dew point or water vapor, and wind, at any pressure level."""

from concurrent.futures import ThreadPoolExecutor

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


def load(date, lead, hours, level, center, width, height, variable="dewpoint"):
    """Load a scalar and the wind at `date` and at every hour after it for `hours` hours.

    Every frame is a forecast of one run, the one that started `lead` hours before `date`.
    HRRR starts a run every hour. With a `lead` of 0 the first frame is the analysis of
    the run, its starting state. Both samples are on one grid, every point of HRRR's grid in
    a rectangle `width` km wide and `height` km high centered on `center` (longitude,
    latitude), with its sides along the grid's axes. A sample is thinned
    with `grid_subsample(factor)`. `level` is in millibars. `variable` is "dewpoint" or
    "water_vapor", the specific humidity in grams of water vapor per kilogram of air.
    """
    file_name, dataset_name = _SCALARS[variable]

    # The pressure-level product holds both scalars and the wind at each level.
    search = f":(?:{file_name}|UGRD|VGRD):{level} mb:"
    run = pd.Timestamp(date) - pd.Timedelta(hours=lead)
    # The files of the frames are fetched at the same time.
    with ThreadPoolExecutor(hours + 1) as executor:
        fetches = []
        for frame in range(hours + 1):
            fetches.append(executor.submit(_fetch, run, lead + frame, search))
    parts = []
    for frame in range(hours + 1):
        path = fetches[frame].result()
        # Without a choice for time differences, xarray warns on every file.
        part = xr.open_dataset(path, engine="cfgrib", decode_timedelta=True)
        parts.append(part.expand_dims(time=[frame]))
    ds = xr.concat(parts, "time")
    ds = ds.isel(y=slice(None, None, -1))
    # The grid is regular in HRRR's projection: one row holds every x, and one column every y.
    longitude = ds.longitude.values - 360
    latitude = ds.latitude.values
    row = LAMBERT.transform_points(PLATE_CARREE, longitude[0, :], latitude[0, :])
    column = LAMBERT.transform_points(PLATE_CARREE, longitude[:, 0], latitude[:, 0])
    ds = ds.assign_coords(x=("x", row[:, 0]), y=("y", column[:, 1]))

    center_x, center_y = LAMBERT.transform_point(*center, PLATE_CARREE)
    half_width = width * KM / 2
    half_height = height * KM / 2
    # The y coordinates run from top to bottom.
    ds = ds.sel(
        x=slice(center_x - half_width, center_x + half_width),
        y=slice(center_y + half_height, center_y - half_height),
    )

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


def _fetch(run, forecast_hour, search):
    """Return the path of the fields `search` of one forecast of `run`, downloaded if need be."""
    forecast = herbie.Herbie(run, model="hrrr", product="prs", fxx=forecast_hour, verbose=False)
    return forecast.download(search)


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    # Reversing y can leave negative strides, which PyTorch rejects.
    return torch.tensor(array.copy(), dtype=torch.float32)

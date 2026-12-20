"""HRRR forecasts via Herbie: dew point or water vapor, and wind, at any pressure level."""

import cartopy.crs as ccrs
import herbie
import pandas as pd
import torch
import xarray as xr

from .samples import Points, ScalarSample, VelocitySample
from .units import HOUR, KM, readable_units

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


def _tensor(array):
    """Convert a NumPy array to a float32 tensor."""
    # Reversing y can leave negative strides, which PyTorch rejects.
    return torch.tensor(array.copy(), dtype=torch.float32)


def load(date, hours, level, center, side, factor=1, variable="dewpoint"):
    """Load a scalar and the wind at `date` and every hour after it for `hours` hours.

    Every frame is a forecast from the run that starts an hour before `date`, so none
    is that run's analysis.

    Both samples share a grid, a square `side` km wide on the map, centered on
    `center` as (longitude, latitude) in degrees, keeping every `factor`-th grid point
    along x and y. `level` is in millibars.

    The scalar is chosen by `variable`: "dewpoint" is the dew point, and "water_vapor"
    is the specific humidity in grams of water vapor per kilogram of air.
    """
    if variable not in _SCALARS:
        raise ValueError(f"variable must be one of {list(_SCALARS)}, not {variable!r}.")
    file_name, dataset_name = _SCALARS[variable]

    # The pressure-level product includes both scalars and the wind at each level.
    search = f":(?:{file_name}|UGRD|VGRD):{level} mb:"
    run = pd.Timestamp(date) - pd.Timedelta(hours=1)
    parts = []
    for frame in range(hours + 1):
        forecast = herbie.Herbie(
            run,
            model="hrrr",
            product="prs",
            fxx=frame + 1,
            verbose=False,
        )
        path = forecast.download(search)
        # Without an explicit choice for time differences, xarray warns on every file.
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
    if ds.sizes["x"] == 0 or ds.sizes["y"] == 0:
        raise ValueError(
            f"The square around {center} misses the HRRR grid. The center is (longitude, latitude)."
        )
    ds = ds.isel(x=slice(None, None, factor), y=slice(None, None, factor))

    T = torch.arange(hours + 1, dtype=torch.float32) * HOUR
    x = _tensor(ds.x.values)
    y = _tensor(ds.y.values)
    # Times count from `date`, which the points remember for their labels.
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
        # The files use kg/kg, which makes the values too small to read or fit easily.
        Z = 1000 * Z
        Z_units = "g/kg"
    UV_units = readable_units(ds.u.attrs.get("units"))
    scalar = ScalarSample(points, Z, Z_units)
    wind = VelocitySample(points, UV, UV_units)
    return scalar, wind

"""Settings of the weather example: HRRR forecasts, or GOES imagery."""

import os

# ----------------------------------------------------------------------------- data
# After a change here, run `cases.py` and every fit script.

# "hrrr" or "goes": the shell scripts in this folder set the environment variable, and
# without it the data are HRRR. Each data set has its own block of settings below.
DATA = os.environ.get("DATA", "hrrr")

# In a block, `width` and `height` are those of each region in km, along the grid's
# axes, and `hours` the hours after the first image. A case's `center` is (longitude,
# latitude) and its `hour` is in UTC.

# HRRR: 3 km, an image every hour, the wind of the forecast. `lead` is the hours from the
# start of the run to the first image, and lead + hours is at most 18. `variable` is
# "water_vapor" or "dewpoint". A case's `level` is in mb.
HRRR = {
    "width": 1200,
    "height": 1200,
    "hours": 4,
    "lead": 3,
    "variable": "dewpoint",
    "cases": [
        {"place": "Carolina", "center": (-84, 35), "date": "2024-09-18", "hour": 6, "level": 500},
        {"place": "Carolina", "center": (-86, 35), "date": "2024-09-29", "hour": 6, "level": 850},
    ],
}
# GOES: 2 km, an image every half hour, the derived motion winds where they are. A case's
# `level` is the ABI band: 8, 9 and 10 are the water vapor bands, from the upper to the
# lower troposphere.
GOES = {
    "width": 999,
    "height": 999,
    "hours": 4,
    "cases": [
        {"place": "Carolina", "center": (-85, 33), "date": "2024-09-18", "hour": 0, "level": 8},
        {"place": "Carolina", "center": (-87, 37), "date": "2024-09-29", "hour": 0, "level": 8},

    ],
}
DATA_SETTINGS = {"hrrr": HRRR, "goes": GOES}[DATA]
WIDTH = DATA_SETTINGS["width"]
HEIGHT = DATA_SETTINGS["height"]
HOURS = DATA_SETTINGS["hours"]
CASES = DATA_SETTINGS["cases"]
# The cases drawn in the figure of the cases.
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `fit_transport.py`.

FLOW = {"hidden": 16, "depth": 2, "n_blocks": 6}
WARP = {"hidden": 8, "depth": 1, "n_blocks": 4}
SCALE = {"hidden": 32, "depth": 1}
RATIO = {"hidden": 32, "depth": 1}
MODEL = {
    "smoothness": 1.5,
    "time_lengthscale_hours": 12,
    # The rough component: its starting variance as a fraction of the smooth one, and its
    # starting lengthscales.
    "rough_fraction": 0.1,
    "rough_lengthscale_km": 50,
    "rough_time_lengthscale_hours": 4,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.05,
}
# Also fit every case with an infinite lengthscale of time.
PURE = False
FIT = {
    # Points drawn at every step, shared equally among the images, at positions drawn
    # afresh in each. None fits all the points at every step.
    "batch_size": 8000,
    "steps": 400,
    "lr_flow": 0.008,
    "lr_warp": 0.004,
    "lr_scale": 0.04,
    "lr_noise": 0.04,
    "lr_lengthscales": 0.02,
    "log_every": 50,
}

# ----------------------------------------------------------------------------- optical flow
# After a change here, run `fit_optical_flow.py`.

# TV-L1 is fit with every attachment.
OPTICAL_FLOW = {"attachments": [10, 20, 30, 40, 50]}

# ----------------------------------------------------------------------------- every fit
# After a change to SEED, run every fit script.

SEED = 0
DEVICE = "cuda"

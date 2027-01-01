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
    "width": 900,
    "height": 900,
    "hours": 4,
    "lead": 3,
    "variable": "dewpoint",
    "cases": [
        {"place": "Carolina", "center": (-84, 35), "date": "2024-09-18", "hour": 6, "level": 500},
        #{"place": "Carolina", "center": (-86, 35), "date": "2024-09-22", "hour": 6, "level": 400},
        #{"place": "Carolina", "center": (-86, 35), "date": "2024-09-29", "hour": 6, "level": 850, "smoothness" : 0.5}
        ],
}
# GOES: 2 km, an image every half hour, the derived motion winds where they are. A case's
# `level` is the ABI band: 8, 9 and 10 are the water vapor bands, from the upper to the
# lower troposphere.
GOES = {
    "width": 900,
    "height": 900,
    "hours": 4,
    "cases": [
        {"place": "Carolina", "center": (-84, 35), "date": "2024-09-18", "hour": 6, "level": 8},
        {"place": "Carolina", "center": (-86, 35), "date": "2024-09-22", "hour": 6, "level": 8},
        {"place": "Carolina", "center": (-86, 35), "date": "2024-09-29", "hour": 6, "level": 8},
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

FLOW = {"hidden": 32, "depth": 2, "n_blocks": 6}
WARP = {"hidden": 32, "depth": 2, "n_blocks": 3}
SCALE = {"hidden": 24, "depth": 2}
# A case may give its own `smoothness`, in place of the one here.
MODEL = {
    "smoothness": 1.5,
    "time_lengthscale_hours": 8,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.05,
}
# Also fit every case with an infinite lengthscale of time.
PURE = False
FIT = {
    # Points drawn at every step, shared equally among the images, at positions drawn
    # afresh in each. None fits all the points at every step. `first_steps` fit the warp and
    # the scale on the first image alone before `steps` fit everything; 0 skips them.
    "batch_size": 6000,
    "first_steps": 100,
    "steps": 600,
    "lr_flow": 0.003,
    "lr_warp": 0.003,
    "lr_scale": 0.03,
    "lr_noise": 0.02,
    "lr_time": 0.02,
    "log_every": 50,
}

# ----------------------------------------------------------------------------- optical flow
# After a change here, run `fit_optical_flow.py`.

# TV-L1 is fit with every attachment.
OPTICAL_FLOW = {"attachments": [15, 25, 35, 45, 55]}

# ----------------------------------------------------------------------------- every fit
# After a change to SEED, run every fit script.

SEED = 0
DEVICE = "cuda"

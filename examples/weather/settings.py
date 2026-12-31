"""Settings of the weather example: HRRR forecasts, or the GEOS-5 Nature Run."""

# ----------------------------------------------------------------------------- data
# After a change here, run `cases.py` and every fit script.

# "hrrr" (3 km, an image every hour, dates since 2014) or "g5nr" (7 km, an image every
# half hour, dates from 2005-05-15 to 2007-06-16).
DATA = "hrrr"
# Side of each region, in km.
SIDE = 1500
# Hours after the first image.
HOURS = 4
# HRRR only: hours from the start of the run to the first image. LEAD + HOURS is at most 18.
LEAD = 3
# Keep every FACTOR-th grid point.
FACTOR = 1
# "water_vapor" or, with HRRR, "dewpoint".
VARIABLE = "dewpoint"

# `center` is (longitude, latitude) and `hour` is in UTC. `level` is in mb with HRRR, and
# a model level with the Nature Run, from 1 at the top of the atmosphere to 72 at the
# surface.
CASES = [
   # {"place": "Carolina", "center": (-84, 32), "date": "2024-09-18", "hour": 6, "level": 400},
    {"place": "Carolina", "center": (-84, 32), "date": "2024-09-18", "hour": 6, "level": 500},
   # {"place": "Carolina", "center": (-84, 32), "date": "2024-09-18", "hour": 6, "level": 600},


]
# The cases drawn in the figure of the cases.
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `fit_transport.py`.

FLOW = {"hidden": 128, "depth": 4, "n_blocks": 10}
WARP = {"hidden": 96, "depth": 2, "n_blocks": 3}
MODEL = {
    "smoothness": 1.5,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
}
# Also fit every case with an infinite lengthscale of time.
PURE = False
FIT = {
    # None fits all the points at every step.
    "batch_size": 3000,
    "max_steps": 600,
    "lr_flow": 0.004,
    "lr_space": 0.003,
    "lr_variance": 0.03,
    "lr_time": 0.02,
    "log_every": 100,
}

# ----------------------------------------------------------------------------- optical flow
# After a change here, run `fit_optical_flow.py`.

# TV-L1 is fit with every attachment.
OPTICAL_FLOW = {"attachments": [10, 20, 30, 40, 50]}

# ----------------------------------------------------------------------------- every fit
# After a change to SEED, run every fit script.

SEED = 0
DEVICE = "cuda"

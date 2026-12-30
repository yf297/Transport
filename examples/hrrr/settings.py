"""Settings of the HRRR example."""

# ----------------------------------------------------------------------------- data
# After a change here, run `cases.py` and every fit script.

# Side of each region, in km.
SIDE = 600
# Hours after the first image.
HOURS = 4
# Hours from the start of the HRRR run to the first image. LEAD + HOURS is at most 18.
LEAD = 3
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 4
# "water_vapor" or "dewpoint".
VARIABLE = "dewpoint"

# `center` is (longitude, latitude), `hour` is in UTC and `level` is in mb.
CASES = [
    #{"place": "Carolina", "center": (-87, 37), "date": "2024-09-28", "hour": 6, "level": 750},
    {"place": "Carolina", "center": (-87, 36), "date": "2024-09-29", "hour": 6, "level": 550},
    {"place": "Carolina", "center": (-87, 36), "date": "2024-09-29", "hour": 6, "level": 650},
    {"place": "Carolina", "center": (-87, 36), "date": "2024-09-29", "hour": 6, "level": 750},
    {"place": "Carolina", "center": (-87, 36), "date": "2024-09-29", "hour": 6, "level": 850}, # smoothness 0.5

]
# The cases drawn in the figure of the cases.
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `fit_transport.py`.

FLOW = {"hidden": 96, "depth": 4, "n_blocks": 8}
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
    "lr_warp": 0.002,
    "lr_variance": 0.04,
    "lr_time_lengthscale": 0.02,
    "log_every": 100,
}

# ----------------------------------------------------------------------------- other methods
# After a change here, run `fit_drift.py` or `fit_optical_flow.py`.

# Every window is fit, and smoothed with every bandwidth.
DRIFT = {
    "windows_km": [144, 192],
    "stride_km": 24,
    "bandwidths_km": [24, 36, 48],
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 256,
}
# TV-L1 is fit with every attachment.
OPTICAL_FLOW = {"attachments": [10, 20, 30, 40, 50]}

# ----------------------------------------------------------------------------- every fit
# After a change to SEED, run every fit script.

SEED = 0
DEVICE = "cuda"

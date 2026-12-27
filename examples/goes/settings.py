"""Settings of the GOES example: the cases, their images, the model and the fit.

This is the only file to edit between runs. `run.py` reads it, and the numbers and the
figure of the paper's GOES section follow. The cases, the hours, the side, the model and
the fit are those of the HRRR example.
"""

# ----------------------------------------------------------------------------- data

# Side of each square region, in km of the satellite's projection.
SIDE = 420
# Band of the imagery. Band 8 is the upper-level water vapor band.
BAND = 8
# Hour of the first image of every case, in UTC.
START_HOUR = 8
# Hours after the first image.
HOURS = 4
# Minutes between the images kept: a multiple of 5, the minutes between CONUS images.
MINUTES = 60
# Keep every FACTOR-th pixel of the 2 km imagery.
FACTOR = 8

# One region and day per case: `center` is (longitude, latitude) and `date` the day.
CASES = [
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18"},
    #{"place": "South Carolina", "center": (-82, 35), "date": "2024-09-19"},
    #{"place": "South Carolina", "center": (-82, 35), "date": "2024-09-20"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-21"},
]
# Positions in CASES of the cases drawn in the figure of the cases.
FIGURE_CASES = [0, 1]

# ----------------------------------------------------------------------------- transport fit

FLOW = {"hidden": 48, "depth": 4, "n_blocks": 4}
MODEL = {
    "smoothness": 1.5,
    # In km of the satellite's projection, as the side is.
    "lengthscale_km": 225,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
    "lengthscale_per_side": 1,
}
FIT = {
    # None fits all the points at every step. A number fits that many random points.
    "batch_size": None,
    "max_steps": 400,
    "lr_flow": 0.004,
    "lr_covariance": 0.02,
    "lr_noise": 0.01,
    "log_every": 150,
}

SEED = 0
DEVICE = "cuda"

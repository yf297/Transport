"""Settings of the HRRR example: the cases, the model and the fits.

This is the only file to edit between runs. `run.py` and `compare.py` read it, and the
numbers, tables and figures of the paper's HRRR section follow. Each part says what to run
again after changing it.
"""

# ----------------------------------------------------------------------------- data
# After a change here, run `run.py` and then `compare.py`.

# Side of each square region, in km.
SIDE = 400
# Pressure level of every case, in mb.
LEVEL = 450
# Hour of the first image of every case, in UTC.
START_HOUR = 4
# Hours after the first image.
HOURS = 4
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 4
# The scalar: "water_vapor" or "dewpoint".
VARIABLE = "dewpoint"

# One region and day per case: `place` names the region in the text and tables (or None
# for its coordinates), `center` is (longitude, latitude) and `date` the day. A case can
# also set its own "side" in km.
CASES = [
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-20"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-22"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-24"},






]
# Positions in CASES of the cases drawn in Figures 1 and 2.
#FIGURE_CASES = [0, 1, 2]
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `run.py` and then `compare.py`. `compare.py` alone would still
# run, on the old fit.

FLOW = {"hidden": 48, "depth": 4, "n_blocks": 4}
MODEL = {
    "smoothness": 1.5,
    "lengthscale_km": 225,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
    "lengthscale_per_side": 8,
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

# ----------------------------------------------------------------------------- comparison
# After a change here, run only `compare.py`.

# `bandwidth_km` is the width of the kernel that smooths the window estimates.
DRIFT = {
    "window_km": 120,
    "stride_km": 30,
    "bandwidth_km": 12,
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 64,
}
# TV-L1 is fit with each of these weights of matching the images, and the one with the
# lowest RMSE on the common set is kept for each case.
OPTICAL_FLOW = {"attachments": [10, 15, 25, 30, 35, 40, 45, 50]}

# ----------------------------------------------------------------------------- both steps
# `run.py` and `compare.py` both use these.

SEED = 0
DEVICE = "cuda"

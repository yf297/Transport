"""Settings of the HRRR example: the cases, the model and the fits.

This is the only file to edit between runs. `run.py` and `compare.py` read it, and the
numbers, tables and figures of the paper's HRRR section follow. Each part says what to run
again after changing it.
"""

# ----------------------------------------------------------------------------- data
# After a change here, run `run.py` and then `compare.py`.

# Side of each square region, in km.
SIDE = 420
# Pressure level of every case, in mb.
LEVEL = 400
# Hours after the first image.
HOURS = 4
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 7
# The scalar: "water_vapor" or "dewpoint".
VARIABLE = "dewpoint"

# One region, day and hour per case: `place` names the region in the saved results (or
# None), `center` is (longitude, latitude), `date` the day and `hour` the hour of the first
# image, in UTC. A case can also set its own "side" in km. The paper names the cases A, B,
# C and so on, in the order of this list.
CASES = [
    # Beryl, just after landfall around 09 UTC (from memory, approximate).
    {"place": "Texas", "center": (-96, 28.6), "date": "2024-07-08", "hour": 7},
    # Debby at landfall around 11 UTC (from memory, approximate).
    {"place": "Florida", "center": (-83.4, 29.7), "date": "2024-08-05", "hour": 9},
    # The slow low over the Carolinas, which barely moves.
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18", "hour": 6},
    # Milton at landfall, at 00 UTC on the 10th.
    {"place": "Gulf coast of Florida", "center": (-83.1, 27.1), "date": "2024-10-09", "hour": 22},
    # Milton crossing Florida, at 06 UTC.
    {"place": "Central Florida", "center": (-81.4, 28.3), "date": "2024-10-10", "hour": 4},
]
# Positions in CASES of the cases drawn in Figure 1. Every other figure draws all cases.
#FIGURE_CASES = [0, 1]
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `run.py` and then `compare.py`. `compare.py` alone would still
# run, on the old fit.

# `limit` is the largest Lipschitz constant of a block of the flow.
FLOW = {"hidden": 48, "depth": 4, "n_blocks": 6, "limit": 0.95}
MODEL = {
    "smoothness": 1.5,
    "lengthscale_km": 225,
    "time_lengthscale_hours": 8,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
    "lengthscale_per_side": 5,
}
# Whether every case is also fit with the lengthscale of time fixed at infinity, the pure
# transport model. That doubles the time of a run.
PURE = False
FIT = {
    # None fits all the points at every step. A number fits that many random points.
    "batch_size": None,
    "max_steps": 400,
    "lr_flow": 0.004,
    "lr_covariance": 0.02,
    "lr_noise": 0.01,
    "log_every": 50,
}

# ----------------------------------------------------------------------------- comparison
# After a change here, run only `compare.py`.

# The drift model is fit with each of these window sides, and each fit is smoothed with a
# kernel of each of these widths. The pair with the lowest RMSE at the centers of the
# largest window, which are the common set, is kept for each case.
DRIFT = {
    "windows_km": [144, 196],
    "stride_km": 24,
    "bandwidths_km": [24, 36, 48],
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 256,
}
# TV-L1 is fit with each of these weights of matching the images, and the one with the
# lowest RMSE on the common set is kept for each case.
OPTICAL_FLOW = {"attachments": [10, 20, 30, 40, 50]}

# ----------------------------------------------------------------------------- both steps
# `run.py` and `compare.py` both use these.

SEED = 0
DEVICE = "cuda"

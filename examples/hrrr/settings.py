"""Settings of the HRRR example: the cases, the model and the fits.

This is the only file to edit between runs. Every script of the example reads it, and the
tables and figures of the paper's HRRR section follow. Each part says what to run again
after changing it. A script that reads a saved fit stops when the fit was made with other
settings than those here, and names the script to run.
"""

# ----------------------------------------------------------------------------- data
# After a change here, run `cases.py` and every fit script again.

# Side of each square region, in km.
SIDE = 200
# Hours after the first image.
HOURS = 4
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 10
# The scalar: "water_vapor" or "dewpoint".
VARIABLE = "dewpoint"

# One region, day, hour, analysis and pressure level per case: `place` names the region in
# the saved results (or None), `center` is (longitude, latitude), `date` the day, `hour`
# the hour of the first image, in UTC, and `level` the pressure level, in mb. Every image
# is a forecast of the one HRRR run whose analysis is at the hour `analysis` of the same
# day, in UTC, which must be at or before `hour`. When the two are equal, the first image
# is the analysis itself. A run reaches 18 hours after its analysis, and 48 hours when its
# analysis is at 00, 06, 12 or 18 UTC. A case can also set its own "side" in km. The paper
# names the cases A, B, C and so on, in the order of this list.
CASES = [
  # {"place": "Chicago", "center": (-88.7, 41.9), "date": "2024-01-12", "hour": 22, "analysis": 22, "level": 500},
    {"place": "the Texas coast", "center": (-96.0, 28.8), "date": "2024-07-08", "hour": 8, "analysis": 8, "level": 500},
   # {"place": "northern Illinois", "center": (-88.5, 41.7), "date": "2024-07-16", "hour": 0, "analysis": 0, "level": 500},
   # {"place": "the Florida Big Bend", "center": (-83.4, 29.7), "date": "2024-08-05", "hour": 9, "analysis": 9, "level": 500},
   # {"place": "the Carolina coast", "center": (-78.1, 32.2), "date": "2024-09-16", "hour": 4, "analysis": 4, "level": 500},
]
# Positions in CASES of the cases drawn in the figure of the cases. Every other figure
# draws all cases. After a change here, run only `cases.py`.
#FIGURE_CASES = [0, 1]
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `fit_transport.py` again.

# `limit` is the largest Lipschitz constant of a block of the flow.
FLOW = {"hidden": 48, "depth": 4, "n_blocks": 4, "limit": 0.95}
MODEL = {
    "smoothness": 1.5,
    "lengthscale_km": 150,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
    "lengthscale_per_side": 6,
}
# Whether every case is also fit with the lengthscale of time fixed at infinity, the pure
# transport model. That doubles the time of a run.
PURE = False
FIT = {
    # None fits all the points at every step. A number fits that many random points.
    "batch_size": 3000,
    "max_steps": 400,
    "lr_flow": 0.003,
    "lr_covariance": 0.02,
    "lr_noise": 0.01,
    "log_every": 100,
}

# ----------------------------------------------------------------------------- other methods
# After a change to DRIFT, run `fit_drift.py` again, and after a change to OPTICAL_FLOW,
# `fit_optical_flow.py`.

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

# ----------------------------------------------------------------------------- every fit
# Every fit sets the seed, so after a change to it, run every fit script again. DEVICE is
# where the transport model and the drift model are fit.

SEED = 0
DEVICE = "cpu"

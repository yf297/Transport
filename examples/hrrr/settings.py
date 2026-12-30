"""Settings of the HRRR example: the cases, the model and the fits.

This is the only file to edit between runs. Every script of the example reads it, and the
tables and figures of the paper's HRRR section follow. Each part says what to run again
after changing it. A script that reads a saved fit stops when the fit was made with other
settings than those here, and names the script to run.
"""

# ----------------------------------------------------------------------------- data
# After a change here, run `cases.py` and every fit script again.

# Side of each square region, in km.
SIDE = 420
# Hours after the first image.
HOURS = 4
# Every image of a case is a forecast of one HRRR run, the one that started this many
# hours before the first image. At 0 the first image would be the run's analysis, its
# starting state, which the model is still adjusting to. HRRR starts a run every hour, and
# a run reaches 18 hours, so LEAD + HOURS can be at most 18.
LEAD = 3
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 4
# The scalar: "water_vapor" or "dewpoint".
VARIABLE = "dewpoint"

# One region, day, hour and pressure level per case: `place` names the region in the saved
# results (or None), `center` is (longitude, latitude), `date` the day, `hour` the hour of
# the first image, in UTC, and `level` the pressure level, in mb. A case can also set its
# own "side" in km. The paper names the cases A, B, C and so on, in the order of this list.
CASES = [
    {"place": "Carolina", "center": (-82, 35), "date": "2024-09-18", "hour": 6, "level": 400},
]
# Positions in CASES of the cases drawn in the figure of the cases. Every other figure
# draws all cases. After a change here, run only `cases.py`.
FIGURE_CASES = list(range(len(CASES)))

# ----------------------------------------------------------------------------- transport fit
# After a change here, run `fit_transport.py` again.

FLOW = {"hidden": 96, "depth": 4, "n_blocks": 4}
# The sizes of the warp are set apart from those of the flow.
WARP = {"hidden": 96, "depth": 4, "n_blocks": 2}
MODEL = {
    "smoothness": 1.5,
    # The lengthscale of space, which stays fixed.
    "lengthscale_km": 150,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
}
# Whether every case is also fit with the lengthscale of time fixed at infinity, the pure
# transport model. That doubles the time of a run.
PURE = False
FIT = {
    # None fits all the points at every step. A number fits that many random points.
    "batch_size": None,
    "max_steps": 600,
    "lr_flow": 0.004,
    "lr_warp": 0.002,
    # The variance and the noise variance share one learning rate.
    "lr_variance": 0.05,
    "lr_time_lengthscale": 0.01,
    "log_every": 100,
}

# ----------------------------------------------------------------------------- other methods
# After a change to DRIFT, run `fit_drift.py` again, and after a change to OPTICAL_FLOW,
# `fit_optical_flow.py`.

# The drift model is fit with each of these window sides, and each fit is smoothed with a
# kernel of each of these widths. The comparison draws the RMSE of every pair, each window
# as a method of its own, at the centers of the largest window, which are the common set.
DRIFT = {
    "windows_km": [144, 192],
    "stride_km": 24,
    "bandwidths_km": [24, 36, 48],
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 256,
}
# TV-L1 is fit with each of these weights of matching the images. The comparison draws the
# RMSE of every one on the common set.
OPTICAL_FLOW = {"attachments": [10, 20, 30, 40, 50]}

# ----------------------------------------------------------------------------- every fit
# Every fit sets the seed, so after a change to it, run every fit script again. DEVICE is
# where the transport model and the drift model are fit.

SEED = 0
DEVICE = "cuda"

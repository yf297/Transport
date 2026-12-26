"""Settings of the HRRR example: the cases, the model and the fits.

This is the only file to edit between runs. `run.py` reads it, and the numbers, tables and
figures of the paper's HRRR section follow.
"""

# Side of each square region, in km.
SIDE = 420
# Hours after the first image.
HOURS = 4
# Keep every FACTOR-th point of HRRR's 3 km grid.
FACTOR = 5
# The scalar: "water_vapor" or "dewpoint".
VARIABLE = "water_vapor"

# One region and time per case: `place` names the region in the text and tables (or None
# for its coordinates), `center` is (longitude, latitude), `date` the first time in UTC and
# `level` the pressure level in mb. A case can also set its own "side" in km.
CASES = [
   # {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18 06:00", "level": 300},
   # {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18 06:00", "level": 500},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-20 06:00", "level": 300},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-20 06:00", "level": 500},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-22 06:00", "level": 300},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-22 06:00", "level": 500},
]
# Positions in CASES of the cases drawn in Figure 1. The first is also drawn in Figure 2.
#FIGURE_CASES = [0, 1]
FIGURE_CASES = list(range(len(CASES)))

SEED = 0
FLOW = {"hidden": 48, "depth": 4, "n_blocks": 4}
MODEL = {
    "smoothness": 1.5,
    "lengthscale_km": 225,
    "time_lengthscale_hours": 12,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.01,
    "lengthscale_per_side": 4,
}
FIT = {
    "batch_size": 3000,
    "batches_per_step": 1,
    "max_steps": 600,
    "lr_flow": 0.004,
    "lr_covariance": 0.02,
    "lr_noise": 0.01,
    "log_every": 150,
}
# `bandwidth_km` is the width of the kernel that smooths the window estimates.
DRIFT = {
    "window_km": 120,
    "stride_km": 30,
    "bandwidth_km": 12,
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 64,
}
OPTICAL_FLOW = {"attachment": 15}
DEVICE = "cuda"

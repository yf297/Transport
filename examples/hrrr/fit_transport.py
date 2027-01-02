"""Fit the transport model to the cases, save the fit and write its table and figures.

    python examples/hrrr/fit_transport.py

The cases are those of cases.py and the settings those below. Each case is loaded
from HRRR and fit, with a lengthscale of time. The fit goes to results/hrrr as
transport.pt, with the cases, their data, the settings, the fitted models and the
estimated winds. The table of the fits and the figures of the estimate and of the
covariance go to paper/generated/hrrr. The table and the figure of the cases are not
written here: run cases.py for those.

This fit is what the other scripts start from. `fit_pure_transport.py` and
`fit_optical_flow.py` compare other methods with it on the same cases. A new fit removes
what the fit before it was compared with.
"""

import cases
from helpers import draw
from helpers import shared

# The sizes of the networks of the flow, the warp and the scale.
FLOW = {"hidden": 32, "depth": 2, "n_blocks": 10}
WARP = {"hidden": 16, "depth": 2, "n_blocks": 10}
SCALE = {"hidden": 32, "depth": 2}
# The smoothness of the kernel, which a case may replace with its own in cases.py, and the
# values at which the fit starts.
COVARIANCE = {
    "smoothness": 1.5,
    "time_lengthscale_hours": 8,
    "space_lengthscale_km": 125,
    # Starting noise variance, as a fraction of the variance.
    "noise_fraction": 0.05,
}
FIT = {
    # Points drawn at every step, shared equally among the images, at positions drawn
    # afresh in each. None fits all the points at every step.
    "batch_size": 5000,
    "steps": 1000,
    "lr_flow": 0.005,
    "lr_warp": 0.005,
    "lr_scale": 0.03,
    "lr_noise": 0.01,
    "lr_time": 0.02,
    # The lengthscale of space has the rate of the scale, for now.
    "lr_space": 0.03,
    "log_every": 25,
}
SEED = 0
DEVICE = "cuda"


def fit():
    """Fit the transport model to every case, save the fit and write its table and figures."""
    # The settings above, which are saved with the fit.
    chosen = {
        "FLOW": FLOW,
        "WARP": WARP,
        "SCALE": SCALE,
        "COVARIANCE": COVARIANCE,
        "FIT": FIT,
        "SEED": SEED,
        "DEVICE": DEVICE,
    }
    samples = cases.load()
    fitted = []
    models = {}
    estimates = {}
    for case in cases.CASES:
        key = shared.case_key(case)
        scalar, wind = samples[key]
        print(f"\n{key}: transport model", flush=True)
        smoothness = shared.case_smoothness(case, chosen)
        time_lengthscale_hours = chosen["COVARIANCE"]["time_lengthscale_hours"]
        gp, estimate, found = shared.fit_model(
            scalar,
            wind,
            smoothness,
            time_lengthscale_hours,
            chosen,
        )
        found["key"] = key
        fitted.append(found)
        models[key] = gp.state_dict()
        estimates[key] = estimate.values

    # What each case's fit found, the parameters of its fitted model, and its estimated
    # wind at the points of its wind, in their order.
    saved = {
        "cases": cases.CASES,
        "samples": samples,
        "settings": chosen,
        "fitted": fitted,
        "models": models,
        "estimates": estimates,
    }
    shared.save_fit(saved)
    # Nothing has been compared with this fit yet, so the table has no pure fit.
    draw.write_fit(saved, None)


if __name__ == "__main__":
    fit()

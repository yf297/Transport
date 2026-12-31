"""Fit the transport model to the cases, and save the fit.

    python examples/weather/fit_transport.py

The cases and every setting are in settings.py, and the cases are read as saved, or
loaded from the data when the data settings changed. Every case is fit with the settings. If
`settings.PURE`, it is fit again with the lengthscale of time fixed at infinity, the pure
transport model. The fit goes to the data's folder of results/: the settings it was made
with and the fitted values of each case in transport.json, and the parameters of the
fitted models and the estimated winds in transport.pt.

Nothing is written into the paper here. `transport_results.py` writes the table of the
fits and draws the figures of the estimate and of the covariance from the saved fit, and
`comparison.py` compares it with the other methods.
"""

import math

import torch

import settings
import shared
import transport
from transport import HOUR


def fit_transport(scalar, wind, time_lengthscale_hours, rough_time_lengthscale_hours):
    """Fit the transport model to one case, starting from these lengthscales of time.

    An infinite lengthscale of time stays infinite. With both infinite this is the pure
    transport model, in which the scalar does not change along a trajectory. Return
    (gp, estimate, fitted): the fitted model, the estimated wind at the points of `wind`,
    and the fitted values of the covariance.
    """
    torch.manual_seed(settings.SEED)
    gp = shared.build_model(scalar, time_lengthscale_hours, rough_time_lengthscale_hours)
    transport.fit_scalar(gp, scalar, reference=wind, device=settings.DEVICE, **settings.FIT)
    # The estimate at every point takes a while on the CPU, where the fit left the model.
    gp.flow.to(settings.DEVICE)
    estimate = gp.flow.velocity(wind.points)
    gp.flow.cpu()

    fitted = {
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "rough_lengthscale_km": gp.rough_lengthscale / transport.KM,
        "rough_time_lengthscale_hours": gp.rough_time_lengthscale / HOUR,
        "noise_variance": gp.noise_variance,
    }
    return gp, estimate, fitted


def fit():
    """Fit the transport model to every case and save the fit."""
    samples = shared.read_cases()
    cases = []
    models = {}
    estimates = {}
    pure_estimates = {}
    for case in settings.CASES:
        key = shared.case_key(case)
        scalar, wind = samples[key]
        print(f"\n{key}: transport model", flush=True)
        # `fit_transport` sets the seed, so a fit depends on no fit before it, and the two
        # fits of a case start from the same flow.
        gp, estimate, fitted = fit_transport(
            scalar,
            wind,
            settings.MODEL["time_lengthscale_hours"],
            settings.MODEL["rough_time_lengthscale_hours"],
        )
        fitted["key"] = key
        models[key] = gp.state_dict()
        estimates[key] = estimate.values
        if settings.PURE:
            print("Pure transport model", flush=True)
            pure_gp, pure_estimate, pure = fit_transport(scalar, wind, math.inf, math.inf)
            # Its lengthscales of time are infinite, which a JSON file cannot hold.
            del pure["time_lengthscale_hours"]
            del pure["rough_time_lengthscale_hours"]
            fitted["pure"] = pure
            pure_estimates[key] = pure_estimate.values
        cases.append(fitted)

    # The parameters of each case's fitted model, and its estimated wind at the points of
    # its wind, in their order.
    saved = {"models": models, "estimates": estimates, "pure_estimates": pure_estimates}
    shared.save_fit("transport", shared.transport_settings(), cases, saved)


if __name__ == "__main__":
    fit()

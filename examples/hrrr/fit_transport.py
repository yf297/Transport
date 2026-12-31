"""Fit the transport model to the HRRR cases, and save the fit.

    python examples/hrrr/fit_transport.py

The cases and every setting are in settings.py. Every case is fit with the settings. If
`settings.PURE`, it is fit again with the lengthscale of time fixed at infinity, the pure
transport model. The fit goes to results/hrrr: the settings it was made with and the
fitted values of each case in transport.json, and the estimated winds in transport.pt.

Nothing is written into the paper here. `transport_results.py` writes the table of the
fits and draws the figure of the estimate from the saved fit, and `comparison.py`
compares it with the other methods.
"""

import math

import torch

import settings
import shared
import transport
from transport import HOUR, KM


def fit_transport(scalar, wind, time_lengthscale_hours):
    """Fit the transport model to one case, starting from this lengthscale of time.

    An infinite lengthscale of time stays infinite. That is the pure transport model, in
    which the scalar does not change along a trajectory. Return (estimate, fitted): the
    estimated wind at the points of `wind`, and the fitted values of the covariance.
    """
    torch.manual_seed(settings.SEED)
    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **settings.FLOW)
    warp = None
    if settings.WARP is not None:
        warp = transport.NeuralWarp(**settings.WARP)
    gp = transport.TransportGP(
        flow=flow,
        warp=warp,
        smoothness=settings.MODEL["smoothness"],
        mean=scalar.mean(),
        variance=scalar.variance(),
        time_lengthscale=time_lengthscale_hours * HOUR,
        space_lengthscale=settings.MODEL["space_lengthscale_km"] * KM,
        noise_variance=settings.MODEL["noise_fraction"] * scalar.variance(),
    )
    transport.fit_scalar(gp, scalar, reference=wind, device=settings.DEVICE, **settings.FIT)
    # The estimate at every point takes a while on the CPU, where the fit left the model.
    flow.to(settings.DEVICE)
    estimate = flow.velocity(wind.points)
    flow.cpu()

    fitted = {
        "variance": gp.variance,
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "space_lengthscales_km": [length / KM for length in gp.space_lengthscales],
        "space_angle_degrees": gp.space_angle,
        "noise_variance": gp.noise_variance,
    }
    return estimate, fitted


def fit():
    """Fit the transport model to every case and save the fit."""
    cases = []
    estimates = {}
    pure_estimates = {}
    for case in settings.CASES:
        key = shared.case_key(case)
        scalar, wind = shared.load_case(case)
        print("\nTransport model", flush=True)
        # `fit_transport` sets the seed, so a fit depends on no fit before it, and the two
        # fits of a case start from the same flow.
        time_lengthscale_hours = settings.MODEL["time_lengthscale_hours"]
        estimate, fitted = fit_transport(scalar, wind, time_lengthscale_hours)
        fitted["key"] = key
        estimates[key] = estimate.values
        if settings.PURE:
            print("Pure transport model", flush=True)
            pure_estimate, pure = fit_transport(scalar, wind, math.inf)
            # Its lengthscale of time is infinite, which a JSON file cannot hold.
            del pure["time_lengthscale_hours"]
            fitted["pure"] = pure
            pure_estimates[key] = pure_estimate.values
        cases.append(fitted)

    # The estimated wind of each case at the points of its HRRR wind, in their order.
    saved = {"estimates": estimates, "pure_estimates": pure_estimates}
    shared.save_fit("transport", shared.transport_settings(), cases, saved)


if __name__ == "__main__":
    fit()

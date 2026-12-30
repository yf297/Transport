"""Fit the drift model to the HRRR cases, and save the fit.

    python examples/hrrr/fit_drift.py

The cases and every setting are in settings.py. Every case is fit with each window of the
settings, and each of those fits is smoothed with each bandwidth. The fit goes to
results/hrrr: the settings it was made with and the windows of each case in drift.json,
and the estimated winds in drift.pt.

Nothing is compared and nothing is written into the paper here. `comparison.py --drift`
reads the saved fit, and draws the RMSE of every window and bandwidth of each case.
"""

import torch

import settings
import shared
import transport
from transport import KM


def fit():
    """Fit the drift model to every case with each window and bandwidth, and save the fit."""
    # The largest window comes last, since its centers are where the methods are compared.
    windows = sorted(settings.DRIFT["windows_km"])
    bandwidths = sorted(settings.DRIFT["bandwidths_km"])
    cases = []
    estimates = {}
    for case in settings.CASES:
        key = shared.case_key(case)
        scalar, wind = shared.load_case(case)
        # The drift model draws no random numbers today. The seed is set all the same, so
        # that a case's fit can never depend on what ran before it.
        torch.manual_seed(settings.SEED)
        described = []
        fields = []
        for window in windows:
            print(f"{key}: drift model with a window of {window:g} km", flush=True)
            drift = transport.Drift(
                scalar,
                window_length=window * KM,
                stride=settings.DRIFT["stride_km"] * KM,
                smoothness=settings.DRIFT["smoothness"],
            )
            drift.fit(
                max_steps=settings.DRIFT["max_steps"],
                chunk=settings.DRIFT["chunk"],
                device=settings.DEVICE,
            )
            smoothed = []
            for bandwidth in bandwidths:
                drift.smooth(bandwidth * KM)
                smoothed.append(drift.velocity.values)
            # The rows of the window's centers among the case's points, and the estimate
            # of each bandwidth, smallest first, at those centers.
            field = {
                "rows": scalar.points.rows_of(drift.points),
                "UV": torch.stack(smoothed, dim=0),
            }
            fields.append(field)
            # The side of the window after rounding to grid steps, and the grid of its
            # centers: the number of images, and of centers along y and along x.
            window_km = 2 * drift.half_width * drift.spacing / KM
            described.append({"window_km": window_km, "grid": list(drift.points.grid)})
        estimates[key] = fields
        cases.append({"key": key, "windows": described})

    shared.save_fit("drift", shared.drift_settings(), cases, estimates)


if __name__ == "__main__":
    fit()

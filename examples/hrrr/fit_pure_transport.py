"""Fit the pure transport model to the cases of the saved transport fit, and add it to the table.

    python examples/hrrr/fit_pure_transport.py

The pure transport model has an infinite lengthscale of time, so its scalar does not change
along a trajectory. The cases, their data and every setting are those saved with the
transport fit, and not those of cases.py and fit_transport.py now, so the two fits differ
in the lengthscale of time alone. The table of the fits is written again with a second row
for each case, with the lengthscale of space, the noise variance and the RMSE of the pure
fit. Nothing is saved.
"""

import math

from helpers import draw
from helpers import shared


def fit():
    """Fit the pure transport model to every case of the saved fit, and write the table again."""
    saved = shared.read_fit()
    chosen = saved["settings"]
    found = []
    for case in saved["cases"]:
        key = shared.case_key(case)
        scalar, wind = saved["samples"][key]
        print(f"\n{key}: pure transport model", flush=True)
        smoothness = shared.case_smoothness(case, chosen)
        gp, estimate, fitted = shared.fit_model(scalar, wind, smoothness, math.inf, chosen)
        rmse = shared.rmse(estimate, wind)
        found.append(
            {
                "key": key,
                "space_lengthscale_km": fitted["space_lengthscale_km"],
                "noise_variance": fitted["noise_variance"],
                "rmse": rmse,
            }
        )

    # One entry per case, in the order of the cases of the transport fit.
    pure = {"cases": found}
    draw.write_fit(saved, pure)


if __name__ == "__main__":
    fit()

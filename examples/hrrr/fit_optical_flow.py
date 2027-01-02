"""Fit TV-L1 optical flow to the cases of the saved transport fit, and draw the comparison.

    python examples/hrrr/fit_optical_flow.py

The cases and their data are those saved with the transport fit, and not those of cases.py
now. Every case is fit with each attachment below. Optical flow has an estimate at every
image but the first, so its RMSE is taken on the HRRR wind from the second image on. The
figure of the comparison (comparison.pdf) goes to paper/generated/hrrr, and a new transport
fit removes it. Nothing is saved in results/. This needs no GPU.
"""

import transport
from helpers import draw
from helpers import shared

# TV-L1 is fit with every attachment.
ATTACHMENTS = [15, 25, 35, 45, 55]


def fit():
    """Fit optical flow to every case of the saved fit, and draw the figure of the comparison."""
    saved = shared.read_fit()
    attachments = sorted(ATTACHMENTS)
    found = []
    for case in saved["cases"]:
        key = shared.case_key(case)
        scalar, wind = saved["samples"][key]
        n_times = scalar.points.grid[0]
        truth = wind.frames(range(1, n_times))
        rmses = []
        for attachment in attachments:
            optical_flow = transport.OpticalFlow(scalar, attachment=attachment)
            optical_flow.fit()
            # The estimate is taken at the grid point nearest to each point of the wind.
            estimate = optical_flow.velocity.nearest(truth.points)
            rmse = shared.rmse(estimate, truth)
            print(f"{key}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
            rmses.append(rmse)
        found.append({"key": key, "rmse": rmses})

    # One entry per case, in the order of the cases of the transport fit, with the RMSE of
    # each attachment, smallest first.
    comparison = {"attachments": attachments, "cases": found}
    draw.write_comparison(saved, comparison)


if __name__ == "__main__":
    fit()

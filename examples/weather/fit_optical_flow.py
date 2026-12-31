"""Fit TV-L1 optical flow to the cases, and save the fit.

    python examples/weather/fit_optical_flow.py

The cases and every setting are in settings.py, and the cases are read as saved, or
loaded from the data when the data settings changed. Every case is fit with each attachment of
the settings. The fit goes to the data's folder of results/: the settings it was made with
in optical_flow.json, and the estimated winds in optical_flow.pt. This needs no GPU.

Nothing is compared and nothing is written into the paper here. `comparison.py` reads the
saved fit, and draws the RMSE of every attachment of each case.
"""

import torch

import settings
import shared
import transport


def fit():
    """Fit optical flow to every case with each attachment, and save the fit."""
    attachments = sorted(settings.OPTICAL_FLOW["attachments"])
    samples = shared.read_cases()
    cases = []
    estimates = {}
    for case in settings.CASES:
        key = shared.case_key(case)
        scalar, wind = samples[key]
        # Optical flow draws no random numbers today. The seed is set all the same, so
        # that a case's fit can never depend on what ran before it.
        torch.manual_seed(settings.SEED)
        fields = []
        for attachment in attachments:
            print(f"{key}: TV-L1 with attachment {attachment:g}", flush=True)
            optical_flow = transport.OpticalFlow(scalar, attachment=attachment)
            optical_flow.fit()
            fields.append(optical_flow.velocity.values)
        # The estimate of each attachment, smallest first, at every point of every image
        # but the first, in the order of the case's points.
        estimates[key] = torch.stack(fields, dim=0)
        cases.append({"key": key})

    shared.save_fit("optical_flow", shared.optical_flow_settings(), cases, estimates)


if __name__ == "__main__":
    fit()

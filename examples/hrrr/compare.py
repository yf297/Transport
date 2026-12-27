"""Compare the transport model with optical flow and the drift model on the HRRR cases.

    python examples/hrrr/compare.py               fit the two methods and compare
    python examples/hrrr/compare.py --no-drift    leave out the drift model

This is the second step, after `run.py`. It loads the cases again, reads the estimates of
the transport model that `run.py` saved in results/hrrr, fits the other methods, and saves
the comparison in comparison.json. `write.py` then writes the numbers and the table of the
comparison into the paper's HRRR section.

settings.py must still hold the cases and the grid of the saved fit.

With --no-drift the drift model is left out, so the comparison is between optical flow and
the transport model, wherever optical flow has an estimate.
"""

import argparse
import json
import math

import torch

import run
import settings
import transport
import write
from transport import KM

# ----------------------------------------------------------------------------- fits


def fit_drift(data):
    """Fit the drift model to one case with each window of the settings, and keep the best.

    Each fit is smoothed with each bandwidth of the settings, and the best pair has the
    lowest RMSE against the HRRR wind. This choice uses the HRRR wind, so it favors the
    drift model. Every pair is compared at the centers of the largest window, which every
    window has. The estimate kept, at those centers, and what the paper says of it are
    added to the case.
    """
    # The largest window comes first, since its centers are where the others are compared.
    windows = sorted(settings.DRIFT["windows_km"], reverse=True)
    tried = []
    lowest = math.inf
    for window in windows:
        drift = transport.Drift(
            data["scalar"],
            window_length=window * KM,
            stride=settings.DRIFT["stride_km"] * KM,
            smoothness=settings.DRIFT["smoothness"],
        )
        drift.fit(
            max_steps=settings.DRIFT["max_steps"],
            chunk=settings.DRIFT["chunk"],
            device=settings.DEVICE,
        )
        # The side of the window after rounding to grid steps, which the paper gives.
        window_km = 2 * drift.half_width * drift.spacing / KM
        tried.append(window_km)
        if window == windows[0]:
            common = drift.points
            truth = data["wind"].at(common).values.numpy()
        for bandwidth in settings.DRIFT["bandwidths_km"]:
            drift.smooth(bandwidth * KM)
            estimate = drift.velocity.at(common)
            rmse = run._rmse(estimate.values.numpy() - truth)
            print(
                f"{data['key']}: drift with window {window_km:g} km and bandwidth "
                f"{bandwidth:g} km, RMSE {rmse:.2f}",
                flush=True,
            )
            if rmse < lowest:
                lowest = rmse
                data["drift"] = estimate
                data["drift_info"] = {
                    "window_km": window_km,
                    "bandwidth_km": bandwidth,
                    "spacing_km": drift.spacing / KM,
                    "center_step": drift.center_step,
                }
    # The windows and bandwidths tried, smallest first, for the paper.
    data["drift_info"]["windows_km"] = sorted(tried)
    data["drift_info"]["bandwidths_km"] = sorted(settings.DRIFT["bandwidths_km"])


def fit_optical_flow(data):
    """Fit TV-L1 to one case with each attachment of the settings, and keep the best.

    The best has the lowest RMSE against the HRRR wind on the common set. This choice uses
    the HRRR wind, so it favors optical flow. The case must already hold the estimates of
    the other methods. Its optical flow and the attachment kept are added to it.
    """
    lowest = math.inf
    for attachment in settings.OPTICAL_FLOW["attachments"]:
        optical_flow = transport.OpticalFlow(data["scalar"], attachment=attachment)
        optical_flow.fit()
        tried = dict(data)
        tried["optical_flow"] = optical_flow.velocity
        common, truth, estimates = common_winds(tried)
        rmse = run._rmse(estimates["of"] - truth)
        print(f"{data['key']}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
        if rmse < lowest:
            lowest = rmse
            data["optical_flow"] = optical_flow.velocity
            data["attachment"] = attachment


# ----------------------------------------------------------------------------- summary


def common_winds(data):
    """Return the common set of one fitted case, and the winds on it.

    The common set is where every method has an estimate: the centers of the drift model's
    largest window, or without it the points of optical flow. The winds are `(n, 2)` arrays: the
    HRRR wind, and the estimates of the methods under their keys in `write.METHODS`.
    """
    with_drift = "drift" in data
    common = data["optical_flow"].points
    if with_drift:
        common = data["drift"].points
    truth = data["wind"].at(common).values.numpy()
    estimates = {
        "tr": data["estimate"].at(common).values.numpy(),
        "of": data["optical_flow"].at(common).values.numpy(),
    }
    if with_drift:
        estimates["drift"] = data["drift"].values.numpy()
    return common, truth, estimates


def summarize(data):
    """Return the numbers the paper uses for the comparison of one case."""
    common, truth, estimates = common_winds(data)
    common_rmse = {}
    for key, values in estimates.items():
        common_rmse[key] = run._rmse(values - truth)
    summary = {
        "key": data["key"],
        "common_grid": list(common.grid),
        "n_common": len(truth),
        "rms_common": run._rmse(truth),
        "common_rmse": common_rmse,
        "attachment": data["attachment"],
    }
    if "drift" in data:
        summary["drift_info"] = data["drift_info"]
    return summary


# ----------------------------------------------------------------------------- compare


def compare(with_drift):
    """Fit the other methods to every case, save the comparison and write it into the paper.

    The drift model is fit only if `with_drift`.
    """
    folder = write.RESULTS
    with open(folder / "results.json") as file:
        fit = json.load(file)
    # The comparison must be made on the data that was fit.
    for name, value in run.data_settings().items():
        if fit["settings"][name] != value:
            raise ValueError(f"{name} in settings.py is not that of the saved fit: run run.py.")
    estimates = torch.load(folder / "estimates.pt")

    summaries = []
    for case in settings.CASES:
        data = run.load_case(case)
        wind = data["wind"]
        values = estimates[data["key"]]
        data["estimate"] = transport.VelocitySample(wind.points, values, wind.units)
        # Neither method draws random numbers today. The seed is set all the same, so that
        # a case's result can never depend on what ran before it.
        torch.manual_seed(settings.SEED)
        if with_drift:
            print(f"{data['key']}: drift model", flush=True)
            fit_drift(data)
        # Optical flow comes last, because its attachment is chosen on the common set,
        # which the drift model sets.
        fit_optical_flow(data)
        summaries.append(summarize(data))

    # The time of the fit is saved with the comparison, so that `write.py` can tell which
    # fit it was made from.
    saved = {
        "fit_time": fit["fit_time"],
        "settings": {"OPTICAL_FLOW": settings.OPTICAL_FLOW},
        "cases": summaries,
    }
    with open(folder / "comparison.json", "w") as file:
        json.dump(saved, file, indent=2)

    print(f"saved {folder}", flush=True)
    write.write_paper()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the methods on the HRRR cases.")
    parser.add_argument("--no-drift", action="store_true", help="leave out the drift model")
    arguments = parser.parse_args()
    compare(with_drift=not arguments.no_drift)

"""Compare the transport model with optical flow and the drift model on the HRRR cases.

    python examples/hrrr/compare.py               fit the two methods and compare
    python examples/hrrr/compare.py --no-drift    leave out the drift model

This is the second step, after `run.py`. It loads the cases again, reads the estimates of
the transport model that `run.py` saved in results/hrrr, fits the other methods, and saves
the comparison in comparison.json and one figure. `write.py` then writes the numbers, the
table and the figures of the comparison into the paper's HRRR section.

settings.py must still hold the cases and the grid of the saved fit.

With --no-drift the drift model is left out, so the comparison is between optical flow and
the transport model, wherever optical flow has an estimate.
"""

import argparse
import json
import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

import run
import settings
import transport
import write
from transport import KM, plot

# ----------------------------------------------------------------------------- fits


def fit_drift(scalar):
    """Fit the drift model to one case.

    Return (velocity, info): the smoothed velocities at the window centers, and the window
    sizes and the bandwidth the paper uses.
    """
    drift = transport.Drift(
        scalar,
        window_length=settings.DRIFT["window_km"] * KM,
        stride=settings.DRIFT["stride_km"] * KM,
        smoothness=settings.DRIFT["smoothness"],
    )
    drift.fit(
        bandwidth=settings.DRIFT["bandwidth_km"] * KM,
        max_steps=settings.DRIFT["max_steps"],
        chunk=settings.DRIFT["chunk"],
        device=settings.DEVICE,
    )
    info = {
        "half_width": drift.half_width,
        "spacing_km": drift.spacing / KM,
        "center_step": drift.center_step,
        "bandwidth_km": drift.bandwidth / KM,
    }
    return drift.velocity, info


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

    The common set is where every method has an estimate: the window centers of the drift
    model, or without it the points of optical flow. The winds are `(n, 2)` arrays: the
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


def common_speeds(data):
    """Return the speed of each wind at every point of the common set of one fitted case.

    The result has one array per wind: "hrrr" for the HRRR wind, and each method's key for
    its estimate.
    """
    common, truth, estimates = common_winds(data)
    speeds = {"hrrr": np.hypot(truth[:, 0], truth[:, 1])}
    for key, values in estimates.items():
        speeds[key] = np.hypot(values[:, 0], values[:, 1])
    return speeds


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


# ----------------------------------------------------------------------------- figure


def figure_speed_scatter(summaries, speeds, path):
    """Draw the speed of each method's estimate against that of the HRRR wind, by point.

    `speeds` holds what `common_speeds` returns for every case. There is one panel per
    case, in one row, with one dot per method at every point of the common set, in space
    and time. A dot on the dashed line has equal speeds. The colors are those of the
    figure of the RMSE.
    """
    methods = write._methods(summaries)
    columns = len(summaries)
    generator = np.random.default_rng(settings.SEED)
    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            1,
            columns,
            figsize=(plot._PANEL_WIDTH * columns, plot._PANEL_HEIGHT),
            squeeze=False,
            layout="constrained",
        )
        for ax, summary, case in zip(axes[0], summaries, speeds):
            x = case["hrrr"]
            dots_x = []
            dots_y = []
            colors = []
            for key, name in methods:
                dots_x.append(x)
                dots_y.append(case[key])
                colors.extend([write.METHOD_COLORS[key]] * len(x))
                # A dot outside the panel, for the legend.
                ax.scatter(-1, -1, color=write.METHOD_COLORS[key], s=2, label=name)
            dots_x = np.concatenate(dots_x)
            dots_y = np.concatenate(dots_y)
            colors = np.array(colors)
            # The dots are drawn in a shuffled order, so that no method's dots sit on top.
            order = generator.permutation(len(dots_x))
            ax.scatter(
                dots_x[order],
                dots_y[order],
                c=colors[order],
                s=2,
                linewidths=0,
                alpha=0.5,
                rasterized=True,
            )
            # Both axes end at the largest speed, rounded up to a multiple of 5.
            limit = 5 * math.ceil(max(x.max(), np.nanmax(dots_y)) / 5)
            ax.plot([0, limit], [0, limit], color="#888888", linewidth=0.7, linestyle="--")
            ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
            # The same ticks on both axes, at round values.
            ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            # The borders and the grid are as in the figure of the RMSE.
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.set_title(summary["tag"], fontsize=plot._STYLE["font.size"], fontweight="semibold")
        # One legend, in the corner of the first panel that the dots leave empty. Its dots
        # are larger than those of the panel, so that their colors show.
        axes[0, 0].legend(
            frameon=False,
            loc="upper left",
            fontsize=plot._STYLE["xtick.labelsize"],
            markerscale=3,
        )
        units = summaries[0]["wind_units"]
        fig.supxlabel(f"HRRR wind speed ({units})", fontsize=plot._STYLE["font.size"])
        fig.supylabel(f"Estimated wind speed ({units})", fontsize=plot._STYLE["font.size"])
        fig.savefig(path)
        plt.close(fig)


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
    speeds = []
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
            drift, drift_info = fit_drift(data["scalar"])
            data["drift"] = drift
            data["drift_info"] = drift_info
        # Optical flow comes last, because its attachment is chosen on the common set,
        # which the drift model sets.
        fit_optical_flow(data)
        summaries.append(summarize(data))
        speeds.append(common_speeds(data))

    # The time of the fit is saved with the comparison, so that `write.py` can tell which
    # fit it was made from.
    saved = {
        "fit_time": fit["fit_time"],
        "settings": {"OPTICAL_FLOW": settings.OPTICAL_FLOW},
        "cases": summaries,
    }
    with open(folder / "comparison.json", "w") as file:
        json.dump(saved, file, indent=2)

    # The figure names the cases and the methods as the paper does.
    labeled = write.merged(fit["cases"], summaries)
    write.label_cases(labeled)
    figure_speed_scatter(labeled, speeds, folder / "speed_scatter.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the methods on the HRRR cases.")
    parser.add_argument("--no-drift", action="store_true", help="leave out the drift model")
    arguments = parser.parse_args()
    compare(with_drift=not arguments.no_drift)

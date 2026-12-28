"""Compare the transport model with optical flow and the drift model on the HRRR cases.

    python examples/hrrr/compare.py               fit the two methods and compare
    python examples/hrrr/compare.py --no-drift    leave out the drift model

This is the second step, after `run.py`. It loads the cases again, reads the estimates of
the transport model that `run.py` saved in results/hrrr, fits the other methods, and saves
the comparison in comparison.json and its figure in comparison.pdf. `write.py` then writes
the numbers and the figure of the comparison into the paper's HRRR section.

The methods compared are the transport model, TV-L1 optical flow, and the drift model with
each window of the settings, each window being a method of its own. TV-L1 is fit with each
attachment of the settings and each drift model is smoothed with each bandwidth: these are
the settings of a method, and the RMSE of every one is saved and drawn.

settings.py must still hold the cases and the grid of the saved fit.

With --no-drift the drift model is left out, so the comparison is between optical flow and
the transport model, wherever optical flow has an estimate.
"""

import argparse
import json

import matplotlib
import matplotlib.patheffects
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import run
import settings
import transport
import write
from transport import KM, plot

# The transport model is the orange of its arrows in Figure 1, and TV-L1 is blue. The
# windows of the drift model share one hue, from this light green for the smallest window
# to this dark green for the largest.
TRANSPORT_COLOR = run.ESTIMATE_COLOR
OPTICAL_FLOW_COLOR = "#257de0"
DRIFT_LIGHT_COLOR = "#3fc4a8"
DRIFT_DARK_COLOR = "#00735f"
# The marks of the legend are gray.
REFERENCE_COLOR = "#8a8a8a"
# The RMS of the HRRR wind is a solid dark line.
RMS_COLOR = "#2b2b2b"
NUMBER_COLOR = "#404040"

# ----------------------------------------------------------------------------- fits


def fit_drift(data):
    """Fit the drift model to one case with each window of the settings.

    Each window is a method of its own. Its fit is smoothed with each bandwidth of the
    settings, and each of those is compared with the HRRR wind at the centers of the
    largest window, which every window has. Those centers become the common set of the
    case. Return the methods, smallest window first.
    """
    # The largest window comes first, since its centers are where the others are compared.
    windows = sorted(settings.DRIFT["windows_km"], reverse=True)
    bandwidths = sorted(settings.DRIFT["bandwidths_km"])
    methods = []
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
        if window == windows[0]:
            data["common"] = drift.points
            data["drift_info"] = {
                "spacing_km": drift.spacing / KM,
                "center_step": drift.center_step,
            }
        rmses = []
        for bandwidth in bandwidths:
            drift.smooth(bandwidth * KM)
            estimate = drift.velocity.at(data["common"])
            rmse = run.rmse(estimate, data["wind"])
            print(
                f"{data['key']}: Drift-{window_km:g}km with bandwidth {bandwidth:g} km, "
                f"RMSE {rmse:.2f}",
                flush=True,
            )
            rmses.append(rmse)
        method = {
            "name": "Drift",
            "window_km": window_km,
            "settings": bandwidths,
            "rmse": rmses,
        }
        methods.append(method)
    methods.reverse()
    return methods


def fit_optical_flow(data):
    """Fit TV-L1 to one case with each attachment of the settings, and return the method.

    Each fit is compared with the HRRR wind on the common set of the case. Without the
    drift model, which sets it, the common set is every point where optical flow has an
    estimate.
    """
    attachments = sorted(settings.OPTICAL_FLOW["attachments"])
    rmses = []
    for attachment in attachments:
        optical_flow = transport.OpticalFlow(data["scalar"], attachment=attachment)
        optical_flow.fit()
        if "common" not in data:
            data["common"] = optical_flow.velocity.points
        estimate = optical_flow.velocity.at(data["common"])
        rmse = run.rmse(estimate, data["wind"])
        print(f"{data['key']}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
        rmses.append(rmse)
    return {"name": "TV-L1", "settings": attachments, "rmse": rmses}


# ----------------------------------------------------------------------------- summary


def summarize(data, methods):
    """Return the numbers of the comparison of one case, all on its common set.

    `methods` holds the other methods of the case, each with the RMSE of every one of its
    settings. The transport model, which has one RMSE, is put first.
    """
    common = data["common"]
    truth = data["wind"].at(common)
    estimate = data["estimate"].at(common)
    transport_model = {"name": "Transport", "settings": [], "rmse": [run.rmse(estimate, truth)]}
    summary = {
        "key": data["key"],
        "common_grid": list(common.grid),
        "n_common": len(truth.values),
        "rms": truth.speed().rms(),
        "methods": [transport_model] + methods,
    }
    if "drift_info" in data:
        summary["drift_info"] = data["drift_info"]
    return summary


# ----------------------------------------------------------------------------- figure


def method_colors(methods):
    """Return the color of each method of a case, in their order."""
    drift_colors = matplotlib.colors.LinearSegmentedColormap.from_list(
        "drift",
        [DRIFT_LIGHT_COLOR, DRIFT_DARK_COLOR],
    )
    n_windows = 0
    for method in methods:
        if method["name"] == "Drift":
            n_windows += 1
    colors = []
    window = 0
    for method in methods:
        if method["name"] == "Transport":
            colors.append(TRANSPORT_COLOR)
        elif method["name"] == "TV-L1":
            colors.append(OPTICAL_FLOW_COLOR)
        else:
            # From 0 for the smallest window to 1 for the largest.
            shade = window / max(n_windows - 1, 1)
            colors.append(drift_colors(shade))
            window += 1
    return colors


def figure_comparison(labels, summaries, units):
    """Draw the figure of the comparison: the RMSE of every method, one panel per case.

    `labels` and `summaries` hold the name and the comparison of each case, and `units`
    those of the wind. In a panel every method has a place along x. The transport model
    is one dot, with a faint line across the panel at its RMSE. Every other method has a
    dot for each of its settings, from left to right as the setting grows: the attachment
    of TV-L1, and the bandwidth of a drift model. Its lowest RMSE is the filled dot, with
    the number under it, and a pale tile spans its settings. A solid dark line is the RMS
    of the HRRR wind on the common set. The panels share one axis, from zero to just above
    the largest RMS of the cases. Return the figure.
    """
    columns = len(summaries)
    largest = max(summary["rms"] for summary in summaries)
    top = 1.08 * largest
    with matplotlib.rc_context(plot.STYLE):
        fig, axes = plt.subplots(
            1,
            columns,
            figsize=(plot.PANEL_WIDTH * columns, 1.2 * plot.PANEL_HEIGHT),
            squeeze=False,
            sharey=True,
            layout="constrained",
        )
        for col in range(columns):
            ax = axes[0, col]
            summary = summaries[col]
            methods = summary["methods"]
            colors = method_colors(methods)
            ax.axhline(summary["rms"], color=RMS_COLOR, linewidth=1.1)
            names = []
            for position in range(len(methods)):
                method = methods[position]
                color = colors[position]
                values = method["rmse"]
                lowest = min(values)
                best = values.index(lowest)
                # How far under the lowest RMSE its number starts, in points.
                gap = 5
                if method["name"] == "Transport":
                    names.append("Transport")
                    places = [position]
                    ax.axhline(lowest, color=color, linewidth=0.8, alpha=0.55, zorder=1)
                else:
                    name = method["name"]
                    if "window_km" in method:
                        name = f"Drift\n{method['window_km']:g} km"
                    names.append(name)
                    # The settings from left to right, a quarter of a place either side.
                    step = 0.5 / max(len(values) - 1, 1)
                    places = [position - 0.25 + step * k for k in range(len(values))]
                    # A pale tile behind the method, from its lowest RMSE to its highest.
                    # The number goes under the tile.
                    margin = 0.035 * top
                    gap = 9
                    tile = Rectangle(
                        (position - 0.38, lowest - margin),
                        0.76,
                        max(values) - lowest + 2 * margin,
                        facecolor=color,
                        alpha=0.14,
                        linewidth=0,
                        zorder=2,
                    )
                    ax.add_patch(tile)
                    ax.plot(places, values, color=color, linewidth=1.0, zorder=3)
                    ax.plot(
                        places,
                        values,
                        "o",
                        color=color,
                        markersize=3.4,
                        markerfacecolor="white",
                        markeredgewidth=0.9,
                        zorder=4,
                    )
                ax.plot(
                    places[best],
                    lowest,
                    "o",
                    color=color,
                    markersize=5.6,
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    zorder=5,
                )
                # A white outline keeps the number clear of a line that crosses it.
                outline = matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")
                ax.annotate(
                    f"{lowest:.2f}",
                    (places[best], lowest),
                    xytext=(0, -gap),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    color=NUMBER_COLOR,
                    fontsize=plot.STYLE["xtick.labelsize"] - 0.5,
                    path_effects=[outline],
                    zorder=6,
                )
            ax.set_xticks(range(len(methods)), names)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(methods) - 0.4)
            ax.set_ylim(0, top)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            # The case's name, in bold as in the other figures.
            ax.set_title(
                f"Case {labels[col]}",
                fontsize=plot.STYLE["font.size"],
                fontweight="semibold",
            )
            if col == 0:
                ax.set_ylabel(f"RMSE ({units})")
        # One legend for every panel, below them: the two kinds of dot and the line.
        handles = [
            Line2D([], [], color=REFERENCE_COLOR, linestyle="", marker="o", markersize=5),
            Line2D(
                [],
                [],
                color=REFERENCE_COLOR,
                linestyle="",
                marker="o",
                markersize=3.4,
                markerfacecolor="white",
            ),
            Line2D([], [], color=RMS_COLOR, linewidth=1.1),
        ]
        names = [
            "Lowest RMSE of a method",
            "Its other settings, growing from left to right",
            "RMS of the HRRR wind",
        ]
        fig.legend(
            handles,
            names,
            frameon=False,
            loc="outside lower center",
            # The legend fills its first column first, so the two kinds of dot are one
            # above the other, and the line is beside them.
            ncols=2,
            fontsize=plot.STYLE["xtick.labelsize"],
        )
        plt.close(fig)
    return fig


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
        scalar, wind = run.load_case(case)
        key = run.case_key(case)
        estimate = transport.VelocitySample(wind.points, estimates[key], wind.units)
        data = {"key": key, "scalar": scalar, "wind": wind, "estimate": estimate}
        # Neither method draws random numbers today. The seed is set all the same, so that
        # a case's result can never depend on what ran before it.
        torch.manual_seed(settings.SEED)
        drift_models = []
        if with_drift:
            print(f"{data['key']}: drift model", flush=True)
            drift_models = fit_drift(data)
        # Optical flow comes last, because it is compared on the common set, which the
        # drift model sets.
        optical_flow = fit_optical_flow(data)
        summaries.append(summarize(data, [optical_flow] + drift_models))

    # The time of the fit is saved with the comparison, so that `write.py` can tell which
    # fit it was made from.
    saved = {
        "fit_time": fit["fit_time"],
        "settings": {"OPTICAL_FLOW": settings.OPTICAL_FLOW},
        "cases": summaries,
    }
    with open(folder / "comparison.json", "w") as file:
        json.dump(saved, file, indent=2)

    # The cases have the letters of the fit.
    write.label_cases(fit["cases"])
    labels = [summary["label"] for summary in fit["cases"]]
    fig = figure_comparison(labels, summaries, wind.units)
    fig.savefig(folder / "comparison.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the methods on the HRRR cases.")
    parser.add_argument("--no-drift", action="store_true", help="leave out the drift model")
    arguments = parser.parse_args()
    compare(with_drift=not arguments.no_drift)

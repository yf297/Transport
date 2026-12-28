"""Draw the figure of the comparison of the methods on the HRRR cases, from the saved fits.

    python examples/hrrr/comparison.py            the transport model and optical flow
    python examples/hrrr/comparison.py --drift    the same, with the drift model

Nothing is fit here. The fits are those `fit_transport.py`, `fit_optical_flow.py` and,
with --drift, `fit_drift.py` saved in results/hrrr. The script stops if one is missing, or
if one was not made with the settings in settings.py, so the fits compared are all of the
same cases and the same seed. Without --drift a saved fit of the drift model is not read.

The methods are compared on the common set of each case, the points where every method
compared has an estimate. Without the drift model these are the points where optical flow
has an estimate, every grid point of every image but the first. With it they are the
centers of the largest window of the drift model, which every smaller window also has,
at every image but the first and the last.

TV-L1 has one RMSE for each attachment, and each window of the drift model, a method of
its own, has one for each bandwidth. All are drawn. The figure (comparison.pdf) goes to
paper/generated/hrrr. This needs no GPU.
"""

import argparse

import matplotlib
import matplotlib.patheffects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import settings
import shared
import transport
from transport import plot

# The transport model is the orange of the arrows of its estimate, and TV-L1 is blue. The
# windows of the drift model share one hue, from this light green for the smallest window
# to this dark green for the largest.
TRANSPORT_COLOR = shared.TRANSPORT_COLOR
OPTICAL_FLOW_COLOR = "#257de0"
DRIFT_LIGHT_COLOR = "#3fc4a8"
DRIFT_DARK_COLOR = "#00735f"
# The marks of the legend are gray.
REFERENCE_COLOR = "#8a8a8a"
# The RMS of the HRRR wind is a solid dark line.
RMS_COLOR = "#2b2b2b"
NUMBER_COLOR = "#404040"

# ----------------------------------------------------------------------------- methods


def optical_flow_method(key, estimates, later, truth):
    """Return TV-L1 in one case, with its RMSE on the common set for each attachment.

    `estimates (n_attachments, N, 2)` holds the saved estimate of each attachment at the
    points `later`, and `truth` the HRRR wind on the common set.
    """
    attachments = sorted(settings.OPTICAL_FLOW["attachments"])
    rmses = []
    for position in range(len(attachments)):
        attachment = attachments[position]
        estimate = transport.VelocitySample(later, estimates[position], truth.units)
        rmse = shared.rmse(estimate.at(truth.points), truth)
        print(f"{key}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
        rmses.append(rmse)
    return {"name": "TV-L1", "settings": attachments, "rmse": rmses}


def drift_methods(key, windows, estimates, points, truth):
    """Return the drift model in one case, each window a method, smallest window first.

    `windows` holds what the saved fit found for each window, and `estimates` the rows of
    its centers among `points`, those of the case, with its saved estimate for each
    bandwidth. `truth` is the HRRR wind on the common set. A method has the RMSE on the
    common set for each bandwidth.
    """
    bandwidths = sorted(settings.DRIFT["bandwidths_km"])
    methods = []
    for window, estimate in zip(windows, estimates):
        centers = points.replace(points.TXY[estimate["rows"]], tuple(window["grid"]))
        rmses = []
        for position in range(len(bandwidths)):
            smoothed = transport.VelocitySample(centers, estimate["UV"][position], truth.units)
            rmse = shared.rmse(smoothed.at(truth.points), truth)
            print(
                f"{key}: Drift-{window['window_km']:g}km with bandwidth "
                f"{bandwidths[position]:g} km, RMSE {rmse:.2f}",
                flush=True,
            )
            rmses.append(rmse)
        method = {
            "name": "Drift",
            "window_km": window["window_km"],
            "settings": bandwidths,
            "rmse": rmses,
        }
        methods.append(method)
    return methods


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
    """Read the saved fits, compare them on the common set of each case and draw the figure.

    The drift model is compared only if `with_drift`.
    """
    transport_fit, transport_saved = shared.load_fit("transport", shared.transport_settings())
    optical_flow_fit, optical_flow_saved = shared.load_fit(
        "optical_flow",
        shared.optical_flow_settings(),
    )
    if with_drift:
        drift_fit, drift_saved = shared.load_fit("drift", shared.drift_settings())

    summaries = []
    for position in range(len(settings.CASES)):
        case = settings.CASES[position]
        key = shared.case_key(case)
        scalar, wind = shared.load_case(case)
        estimate = transport.VelocitySample(
            wind.points,
            transport_saved["estimates"][key],
            wind.units,
        )
        # Optical flow has an estimate at every point of every image but the first.
        n_times = wind.points.grid[0]
        later = wind.points.frames(range(1, n_times))

        common = later
        if with_drift:
            # The largest window is the last one saved.
            window = drift_fit["cases"][position]["windows"][-1]
            rows = drift_saved[key][-1]["rows"]
            common = wind.points.replace(wind.points.TXY[rows], tuple(window["grid"]))
        truth = wind.at(common)
        print(f"{key}: common set of {len(truth.values):,} points", flush=True)

        transport_rmse = shared.rmse(estimate.at(common), truth)
        print(f"{key}: Transport, RMSE {transport_rmse:.2f}", flush=True)
        methods = [{"name": "Transport", "settings": [], "rmse": [transport_rmse]}]
        methods.append(optical_flow_method(key, optical_flow_saved[key], later, truth))
        if with_drift:
            windows = drift_fit["cases"][position]["windows"]
            methods += drift_methods(key, windows, drift_saved[key], wind.points, truth)
        summaries.append({"rms": truth.speed().rms(), "methods": methods})

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_comparison(shared.case_labels(), summaries, wind.units)
    fig.savefig(folder / "comparison.pdf")
    print(f"wrote comparison.pdf in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the methods on the HRRR cases.")
    parser.add_argument("--drift", action="store_true", help="compare the drift model too")
    arguments = parser.parse_args()
    compare(with_drift=arguments.drift)

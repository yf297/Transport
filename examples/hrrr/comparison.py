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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import settings
import shared
import transport
from transport import plot

# The transport model is the orange of the arrows of its estimate.
TRANSPORT_COLOR = shared.TRANSPORT_COLOR
# TV-L1 is one blue, from light for the smallest attachment to dark for the largest.
OPTICAL_FLOW_LIGHT_COLOR = "#9cc3e6"
OPTICAL_FLOW_DARK_COLOR = "#12467f"
# The drift model is one purple, from light for the smallest bandwidth to dark for the largest.
DRIFT_LIGHT_COLOR = "#c7b2e3"
DRIFT_DARK_COLOR = "#4b2e83"
# The background of the block of a case.
BLOCK_COLOR = "#f4f4f4"
# The RMS of the wind, beside a block.
NOTE_COLOR = "#555555"
DOT_SIZE = 5.5
# The heights of one lane, of the gap between two blocks, and of the axis with the legends,
# in inches.
LANE_HEIGHT = 0.2
GAP_HEIGHT = 0.15
LEGEND_HEIGHT = 0.9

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


def shades(light, dark, count):
    """Return `count` colors, from `light` for the first to `dark` for the last."""
    colormap = matplotlib.colors.LinearSegmentedColormap.from_list("shades", [light, dark])
    colors = []
    for position in range(count):
        colors.append(colormap(position / max(count - 1, 1)))
    return colors


def draw_dots(ax, lane, values, colors):
    """Draw the RMSE of each setting of a method as a dot in its lane."""
    for value, color in zip(values, colors):
        ax.plot(
            value,
            lane,
            "o",
            color=color,
            markersize=DOT_SIZE,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=3,
        )


def draw_legend(fig, title, place, colors, names):
    """Draw a legend under the blocks, with a dot of each color beside its name."""
    handles = []
    for color, name in zip(colors, names):
        handle = Line2D([], [], linestyle="", marker="o", color=color, markersize=DOT_SIZE)
        handles.append(handle)
    fig.legend(
        handles,
        names,
        title=title,
        loc=place,
        ncols=len(handles),
        frameon=False,
        fontsize=plot.STYLE["xtick.labelsize"],
        title_fontsize=plot.STYLE["xtick.labelsize"],
        handletextpad=0.1,
        columnspacing=0.9,
        alignment="left",
    )


def figure_comparison(labels, summaries, units):
    """Draw the figure of the comparison: the RMSE of every method, one block per case.

    `labels` and `summaries` hold the name and the comparison of each case, and `units`
    those of the wind. The blocks are sorted by the RMS of the HRRR wind on the common
    set, the largest at the top. That RMS is written beside the block. A block has one
    lane for each method: the transport model, TV-L1, then each window of the drift
    model. A lane has one dot at the RMSE of each setting of its method. The dots of
    TV-L1 darken as the attachment grows, and those of a drift model as the bandwidth
    grows. The blocks share one axis, which starts at zero. Return the figure.
    """
    n_cases = len(summaries)
    n_lanes = len(summaries[0]["methods"])
    rms = [summary["rms"] for summary in summaries]
    # The cases from the largest RMS of the wind to the smallest.
    order = np.argsort(rms)[::-1]
    height = n_cases * (n_lanes * LANE_HEIGHT + GAP_HEIGHT) + LEGEND_HEIGHT
    with matplotlib.rc_context(plot.STYLE):
        fig, axes = plt.subplots(
            n_cases,
            1,
            figsize=(3 * plot.PANEL_WIDTH, height),
            squeeze=False,
            sharex=True,
            layout="constrained",
        )
        for row in range(n_cases):
            ax = axes[row, 0]
            case = order[row]
            summary = summaries[case]
            methods = summary["methods"]
            names = []
            for lane in range(len(methods)):
                method = methods[lane]
                values = method["rmse"]
                if method["name"] == "Transport":
                    names.append("Transport")
                    draw_dots(ax, lane, values, [TRANSPORT_COLOR])
                elif method["name"] == "TV-L1":
                    names.append("TV-L1")
                    colors = shades(OPTICAL_FLOW_LIGHT_COLOR, OPTICAL_FLOW_DARK_COLOR, len(values))
                    draw_dots(ax, lane, values, colors)
                else:
                    names.append(f"Drift, {method['window_km']:g} km")
                    colors = shades(DRIFT_LIGHT_COLOR, DRIFT_DARK_COLOR, len(values))
                    draw_dots(ax, lane, values, colors)
            ax.set_yticks(range(len(methods)), names)
            # The first lane is at the top.
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.tick_params(axis="y", length=0)
            ax.set_facecolor(BLOCK_COLOR)
            ax.grid(color="white", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            # Only the last block has the axis of the RMSE.
            if row < n_cases - 1:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", length=0)
            ax.set_ylabel(
                f"Case {labels[case]}",
                rotation=0,
                ha="right",
                va="center",
                fontweight="bold",
            )
            ax.annotate(
                f"wind RMS\n{summary['rms']:.1f} {units}",
                (1, 0.5),
                xycoords="axes fraction",
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=NOTE_COLOR,
                fontsize=plot.STYLE["xtick.labelsize"],
            )
        axes[-1, 0].set_xlim(left=0)
        axes[-1, 0].set_xlabel(f"RMSE ({units})")
        fig.align_ylabels()

        # The legends. Every case has the same methods, in the same order: the transport
        # model, TV-L1, then the windows of the drift model, which share their bandwidths.
        methods = summaries[0]["methods"]
        attachments = methods[1]["settings"]
        colors = shades(OPTICAL_FLOW_LIGHT_COLOR, OPTICAL_FLOW_DARK_COLOR, len(attachments))
        names = [f"{attachment:g}" for attachment in attachments]
        draw_legend(fig, "TV-L1 penalty $\\lambda$", "outside lower left", colors, names)
        if len(methods) > 2:
            bandwidths = methods[2]["settings"]
            colors = shades(DRIFT_LIGHT_COLOR, DRIFT_DARK_COLOR, len(bandwidths))
            names = [f"{bandwidth:g} km" for bandwidth in bandwidths]
            draw_legend(fig, "Drift bandwidth", "outside lower right", colors, names)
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
        # The transport model, then TV-L1, then the windows of the drift model.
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

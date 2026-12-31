"""Draw the figure of the comparison of the methods on the cases, from the saved fits.

    python examples/weather/comparison.py

Nothing is fit here. The fits are those `fit_transport.py` and `fit_optical_flow.py` saved
in the data's folder of results/, and the cases are read as saved. The
script stops if a file is missing, or if one was not made with the settings in
settings.py, so the fits compared are all of the same cases and the same seed.

The methods are compared on the common set of each case: the points of the data's wind
from the second image on, where optical flow has an estimate.

TV-L1 has one RMSE for each attachment. All are drawn. The figure (comparison.pdf) goes to
the data's folder of paper/generated. This needs no GPU.
"""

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
# TV-L1 is blue, from a pale blue for the smallest attachment to navy for the largest.
OPTICAL_FLOW_COLORS = ["#a8d8f8", "#1f77d0", "#061a40"]
# The background of the block of a case.
BLOCK_COLOR = "#f4f4f4"
# The RMS of the wind, beside a block.
NOTE_COLOR = "#555555"
DOT_SIZE = 6.5
# The heights of one lane, of the gap between two blocks, and of the axis with the legends,
# in inches.
LANE_HEIGHT = 0.2
GAP_HEIGHT = 0.15
LEGEND_HEIGHT = 0.9

# ----------------------------------------------------------------------------- methods


def optical_flow_method(key, estimates, scalar, truth):
    """Return TV-L1 in one case, with its RMSE on the common set for each attachment.

    `estimates (n_attachments, N, 2)` holds the saved estimate of each attachment at every
    point of every image of `scalar` but the first, and `truth` the data's wind on the
    common set. The estimate is taken at the grid point nearest to each point of the wind.
    """
    attachments = sorted(settings.OPTICAL_FLOW["attachments"])
    n_times = scalar.points.grid[0]
    later = scalar.points.frames(range(1, n_times))
    rmses = []
    for position in range(len(attachments)):
        attachment = attachments[position]
        estimate = transport.VelocitySample(later, estimates[position], truth.units)
        rmse = shared.rmse(estimate.nearest(truth.points), truth)
        print(f"{key}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
        rmses.append(rmse)
    return {"name": "TV-L1", "settings": attachments, "rmse": rmses}


# ----------------------------------------------------------------------------- figure


def shades(ramp, count):
    """Return `count` colors evenly along `ramp`, a list of colors from light to dark."""
    colormap = matplotlib.colors.LinearSegmentedColormap.from_list("shades", ramp)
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


def draw_value(ax, lane, value):
    """Write a dot's RMSE just left of it, where no other dot of its lane can be."""
    ax.annotate(
        f"{value:.2f}",
        (value, lane),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=NOTE_COLOR,
        fontsize=plot.STYLE["xtick.labelsize"],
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
    those of the wind. The blocks are sorted by the RMS of the data's wind on the common
    set, the largest at the top. That RMS is written beside the block. A block has one
    lane for each method: the transport model, then TV-L1. A lane has one dot at the RMSE
    of each setting of its method, and the smallest RMSE of the lane is written left of its
    dot. The dots of TV-L1 darken as the attachment grows. The blocks share one axis, which
    starts at zero. Return the figure.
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
                else:
                    names.append("TV-L1")
                    colors = shades(OPTICAL_FLOW_COLORS, len(values))
                    draw_dots(ax, lane, values, colors)
                # The transport model's RMSE, and the best of TV-L1's, as numbers.
                draw_value(ax, lane, min(values))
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
            # The case's name, in bold on two lines.
            ax.set_ylabel(
                labels[case].replace(", ", "\n"),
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

        # The legend. Every case has the same methods, in the same order: the transport
        # model, then TV-L1.
        attachments = summaries[0]["methods"][1]["settings"]
        colors = shades(OPTICAL_FLOW_COLORS, len(attachments))
        names = [f"{attachment:g}" for attachment in attachments]
        draw_legend(fig, "TV-L1 penalty $\\lambda$", "outside lower left", colors, names)
        plt.close(fig)
    return fig


# ----------------------------------------------------------------------------- compare


def compare():
    """Read the saved fits, compare them on the common set of each case and draw the figure."""
    transport_fit, transport_saved = shared.load_fit("transport", shared.transport_settings())
    optical_flow_fit, optical_flow_saved = shared.load_fit(
        "optical_flow",
        shared.optical_flow_settings(),
    )

    samples = shared.read_cases()

    summaries = []
    for case in settings.CASES:
        key = shared.case_key(case)
        scalar, wind = samples[key]
        estimate = transport.VelocitySample(
            wind.points,
            transport_saved["estimates"][key],
            wind.units,
        )
        # Optical flow has an estimate at every image but the first, so the common set is
        # the wind from the second image on.
        n_times = len(wind.points.T.unique())
        later = range(1, n_times)
        truth = wind.frames(later)
        print(f"{key}: common set of {len(truth.values):,} points", flush=True)

        transport_rmse = shared.rmse(estimate.frames(later), truth)
        print(f"{key}: Transport, RMSE {transport_rmse:.2f}", flush=True)
        # The transport model, then TV-L1.
        methods = [{"name": "Transport", "settings": [], "rmse": [transport_rmse]}]
        methods.append(optical_flow_method(key, optical_flow_saved[key], scalar, truth))
        summaries.append({"rms": truth.speed().rms(), "methods": methods})

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_comparison(shared.case_labels(), summaries, wind.units)
    fig.savefig(folder / "comparison.pdf")
    print(f"wrote comparison.pdf in {folder}", flush=True)


if __name__ == "__main__":
    compare()

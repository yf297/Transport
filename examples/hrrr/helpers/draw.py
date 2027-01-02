"""The tables and the figures of the HRRR example, written to paper/generated/hrrr.

`write_cases` writes the table and the figure of the cases, `write_fit` the table of the
transport fits and the figures of the estimate and of the covariance, and
`write_comparison` the figure of the comparison with TV-L1 optical flow. The methods are
compared on the common set of each case: the points of the HRRR wind from the second image
on, where optical flow has an estimate.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

import transport
from helpers import shared
from transport import plot

# The transport model is this bright orange: the arrows of its estimate, and its dot in the
# figure of the comparison.
TRANSPORT_COLOR = "#ff8c1a"
# The line of the RMSE is a dark purple, and that of the RMS of the wind gray.
ERROR_LINE_COLOR = "#3d1785"
RMS_LINE_COLOR = "#8a8a8a"
# A dark ring marks, on those lines, the image at which the estimate is drawn.
RING_COLOR = "#2b2b2b"
# The number of lines of a deformation grid across the region, each way.
GRID_LINES = 15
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


# ----------------------------------------------------------------------------- cases


def degrees(center):
    r"""Return (longitude, latitude) as 86.00$^\circ$W, 45.00$^\circ$N."""
    longitude = center[0]
    latitude = center[1]
    east_west = "E"
    if longitude < 0:
        east_west = "W"
    north_south = "N"
    if latitude < 0:
        north_south = "S"
    return (
        f"{abs(longitude):.2f}$^\\circ${east_west}, "
        f"{abs(latitude):.2f}$^\\circ${north_south}"
    )


def describe(case, wind):
    """Return what the table of the cases gives for one case."""
    points = wind.points
    times = points.T.unique().tolist()
    speed = wind.speed()
    return {
        "place": case.get("place"),
        "center": list(case["center"]),
        "date": case["date"],
        "level": shared.level_label(case),
        "first_time": points.time_label(times[0]).replace(" UTC", ""),
        "last_time": points.time_label(times[-1]).replace(" UTC", ""),
        "rms": speed.rms(),
        "maximum": speed.values.max().item(),
    }


def cases_table(summaries):
    """Return the table of the cases: where and when each is, and its wind.

    The wind is given by its RMS and its maximum speed.
    """
    head = ["Center", "Date", "Time (UTC)", "Level", "RMS", "Max"]
    align = "lllrrr"
    rows = []
    for s in summaries:
        cells = [
            degrees(s["center"]),
            s["date"],
            f"{s['first_time']}--{s['last_time']}",
            s["level"],
            f"{s['rms']:.1f}",
            f"{s['maximum']:.1f}",
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return shared.tabular(align, head, "\n".join(rows))


def print_cases_table(summaries):
    """Print the table of the cases as plain text, to read in the terminal.

    It has the numbers of `cases_table`, with the place of each case first.
    """
    head = ["place", "center", "date", "time (UTC)", "level", "RMS", "max"]
    rows = [head]
    for s in summaries:
        center = s["center"]
        cells = [
            str(s["place"]),
            f"({center[0]:g}, {center[1]:g})",
            s["date"],
            f"{s['first_time']}-{s['last_time']}",
            s["level"],
            f"{s['rms']:.2f}",
            f"{s['maximum']:.2f}",
        ]
        rows.append(cells)
    shared.print_rows(rows)


def figure_cases(labels, scalars):
    """Draw Figure 1: one row per case, the scalar at three images.

    `labels` and `scalars` hold the name and the scalar of each case drawn. The scalar is
    drawn at the first, the middle and the last image, with one color scale for the row.
    Return the figure.
    """
    rows = len(scalars)
    columns = 3
    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(
            figsize=(plot.PANEL_WIDTH * columns, plot.PANEL_HEIGHT * rows),
            layout="constrained",
        )
        # Each row is drawn in the projection of its own case.
        grid = fig.add_gridspec(rows, columns)
        axes = np.empty((rows, columns), dtype=object)
        for row in range(rows):
            for column in range(columns):
                proj = scalars[row].points.proj
                axes[row, column] = fig.add_subplot(grid[row, column], projection=proj)
        for row in range(rows):
            scalar = scalars[row]
            extent = plot.map_extent(scalar)
            scale = plot.color_scale(scalar)
            times = scalar.points.T.unique().tolist()
            middle = times[len(times) // 2]
            plot.draw_scalar(axes[row, 0], scalar, times[0], extent, scale)
            plot.draw_scalar(axes[row, 1], scalar, middle, extent, scale)
            plot.draw_scalar(axes[row, 2], scalar, times[-1], extent, scale)
            colorbar = fig.colorbar(scale, ax=axes[row, :], shrink=0.8, extend="both")
            colorbar.set_label(f"Dew point ({scalar.units})")
            # The case's name, in bold on two lines, left of the row's y labels.
            axes[row, 0].text(
                -0.5,
                0.5,
                labels[row].replace(", ", "\n"),
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="semibold",
            )
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        plt.close(fig)
    return fig


def write_cases(cases, samples):
    """Write the table and the figure of the cases, and print the table.

    `cases` holds the cases, as cases.py lists them, and `samples` the (scalar, wind) of
    each by its key.
    """
    labels = []
    summaries = []
    scalars = []
    for case in cases:
        scalar, wind = samples[shared.case_key(case)]
        labels.append(shared.figure_label(case))
        summaries.append(describe(case, wind))
        scalars.append(scalar)

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(labels, scalars)
    fig.savefig(folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)
    print_cases_table(summaries)


# ----------------------------------------------------------------------------- transport fit


def power_of_ten(value):
    """Return the value as a number times a power of ten, with the exponent in small type."""
    # Python writes the value as 7.78e-02: the number, then the power.
    number, power = f"{value:.2e}".split("e")
    return f"${number} \\cdot 10^{{\\scriptscriptstyle {int(power)}}}$"


def bold(text):
    """Return the text in bold."""
    return f"\\textbf{{{text}}}"


def fit_table(summaries):
    """Return the table of fitted parameters, RMS wind and RMSE.

    The lengthscale of time is in hours and that of space in km. With the pure transport
    model, a case has a second row, its fit with the lengthscale of time fixed at infinity.
    The lower RMSE of the two is then in bold, and a line divides the cases.
    """
    head = [
        "Case",
        "$\\hat l_0$",
        "$\\hat l$",
        "$\\hat\\tau^2$",
        "RMS",
        "RMSE",
    ]
    align = "lccccc"

    rows = []
    for i, s in enumerate(summaries):
        with_pure = "pure" in s
        rmse = f"{s['rmse']:.2f}"
        if with_pure:
            pure = s["pure"]
            pure_rmse = f"{pure['rmse']:.2f}"
            if s["rmse"] < pure["rmse"]:
                rmse = bold(rmse)
            else:
                pure_rmse = bold(pure_rmse)
        if with_pure and i > 0:
            rows.append("\\midrule")
        cells = [
            s["label"],
            f"{s['time_lengthscale_hours']:.1f}",
            f"{s['space_lengthscale_km']:.0f}",
            power_of_ten(s["noise_variance"]),
            f"{s['rms']:.2f}",
            rmse,
        ]
        rows.append(" & ".join(cells) + " \\\\")
        if not with_pure:
            continue
        cells = [
            "",
            "$\\infty$",
            f"{pure['space_lengthscale_km']:.0f}",
            power_of_ten(pure["noise_variance"]),
            "",
            pure_rmse,
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return shared.tabular(align, head, "\n".join(rows))


def rms_at_images(speed):
    """Return the RMS of a speed at every image, as a list."""
    n_times = len(speed.points.T.unique())
    curve = []
    for frame in range(n_times):
        curve.append(speed.frames(frame).rms())
    return curve


def error_curves(winds, estimates):
    """Return the RMS of each wind and the RMSE of each estimate at every image, and a top.

    The lists hold one curve per case: the RMS of the data's wind and the RMSE of the
    estimate. The top is a little above every curve, for the panels to share.
    """
    wind_curves = []
    curves = []
    for wind, estimate in zip(winds, estimates):
        error = estimate - wind
        wind_curves.append(rms_at_images(wind.speed()))
        curves.append(rms_at_images(error.speed()))
    top = 1.1 * np.max(wind_curves + curves)
    return wind_curves, curves, top


def draw_errors(ax, hours, middle, wind_curve, curve, top, units):
    """Draw the RMS of the wind and the RMSE of the estimate at every image, as lines.

    `hours` are the clock times of the images and `middle` the position of the middle one,
    which a ring marks on both lines. The axis runs from zero to `top`.
    """
    ax.plot(
        hours,
        wind_curve,
        color=RMS_LINE_COLOR,
        linewidth=1.3,
        marker=".",
        label="RMS of the HRRR wind",
    )
    ax.plot(
        hours,
        curve,
        color=ERROR_LINE_COLOR,
        linewidth=1.3,
        marker=".",
        label="RMSE of the estimate",
    )
    for line in (wind_curve, curve):
        ax.plot(
            [hours[middle]],
            [line[middle]],
            "o",
            markersize=6.5,
            markerfacecolor="none",
            markeredgecolor=RING_COLOR,
            markeredgewidth=0.9,
        )
    ax.set_ylim(0, top)
    ax.set_ylabel(units)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def figure_estimate(labels, winds, estimates):
    """Draw Figure 2: the wind and the estimate of each case at its middle image, and the RMSE.

    `labels`, `winds` and `estimates` hold the name, the HRRR wind and the estimate of each
    case. A case is one row.

    The first column draws the HRRR wind at the middle image, under its time, and the
    second the estimate there, in orange. Their arrows are at the same places, and a key
    above the first panel gives their length.

    The third column draws the RMSE of the estimate at every image, with a gray line for
    the RMS of the HRRR wind and a ring at the middle image on both lines. The panels share
    one range, and the legend is below them, clear of the lines. Return the figure.
    """
    rows = len(winds)
    wind_curves, curves, top = error_curves(winds, estimates)
    # A little more than the rows, for the legend below.
    height = plot.PANEL_HEIGHT * (rows + 0.15)

    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(figsize=(3 * plot.PANEL_WIDTH, height), layout="constrained")
        # The maps are in the projection of their own case, and the line panels are not,
        # so each panel is made alone.
        grid = fig.add_gridspec(rows, 3)
        axes = np.empty((rows, 3), dtype=object)
        for row in range(rows):
            points = winds[row].points
            times = points.T.unique().tolist()
            middle = len(times) // 2
            extent = plot.map_extent(winds[row])

            ax = fig.add_subplot(grid[row, 0], projection=points.proj)
            arrows = plot.draw_velocity(ax, winds[row], times[middle], extent, plot.ARROW_COLOR)
            if row == 0:
                plot.draw_key(ax, arrows, winds[row].units)
            # The case's name, in bold on two lines, left of the row's y labels.
            ax.text(
                -0.5,
                0.5,
                labels[row].replace(", ", "\n"),
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="semibold",
            )
            axes[row, 0] = ax

            ax = fig.add_subplot(grid[row, 1], projection=points.proj)
            plot.draw_velocity(
                ax,
                estimates[row],
                times[middle],
                extent,
                TRANSPORT_COLOR,
            )
            axes[row, 1] = ax

            ax = fig.add_subplot(grid[row, 2])
            # The clock times of this case's images.
            hours = []
            for time in times:
                hours.append(points.time_label(time).replace(" UTC", ""))
            draw_errors(ax, hours, middle, wind_curves[row], curves[row], top, winds[row].units)
            axes[row, 2] = ax
        # The names of the columns of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        names = ["HRRR wind", "Transport estimate"]
        for ax, name in zip(axes[0], names):
            ax.set_title(name, fontsize=plot.STYLE["font.size"], fontweight="semibold", pad=14)
        # Labels only on the outer edges of the maps. The times of the images stay on every
        # line panel, as they are the case's own.
        maps = axes[:, :2]
        for ax in maps[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in maps[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        axes[-1, 2].set_xlabel("Time (UTC)")
        # One legend for the line panels, below them. Every one has the same lines, so the
        # last one gives the legend.
        handles, names = axes[-1, 2].get_legend_handles_labels()
        fig.legend(
            handles,
            names,
            frameon=False,
            loc="outside lower center",
            ncols=len(names),
            fontsize=plot.STYLE["xtick.labelsize"],
        )
        plt.close(fig)
    return fig


def standard_deviation(gp, scalar):
    """Return the fitted standard deviation of the scalar at the first image, as a sample.

    The labels of the first image are its positions, so this is the standard deviation
    as a function of position there. It is carried along the trajectories after.
    """
    first = scalar.frames(0)
    TXY = gp.flow.scaling(first.points.TXY)
    sd = gp.standard_deviation(TXY)
    return transport.ScalarSample(first.points, sd, scalar.units)


def warp_coordinates(gp, scalar):
    """Return the warp at the grid of the first image, `(n_y, n_x, 2)`.

    The warp is of the labels, which at the first image are the positions. The scaling
    brings the warp back to the units of the points, so that a warp that moves nothing
    gives the positions themselves.
    """
    scaling = gp.flow.scaling
    first = scalar.frames(0).points
    XY = scaling(first.TXY)[:, 1:]
    with torch.no_grad():
        warped = gp.warp(XY)
    coordinates = scaling.center + scaling.length_scale * warped
    return coordinates.unflatten(0, first.grid[1:])


def flow_coordinates(gp, scalar):
    """Return the labels the flow gives the grid of the last image, `(n_y, n_x, 2)`.

    The last image is at time 1 in model units. The label of a point there is the position
    its particle had at the first image, so the level sets of the labels are the lines of
    the first image's grid, carried by the flow to the last image. The scaling brings the
    labels back to the units of the points, so that a flow that moves nothing gives the
    positions themselves.
    """
    scaling = gp.flow.scaling
    last = scalar.frames(-1).points
    with torch.no_grad():
        labels = gp.flow(scaling(last.TXY))
    coordinates = scaling.center + scaling.length_scale * labels
    return coordinates.unflatten(0, last.grid[1:])


def figure_covariance(labels, scalars, gps):
    """Draw Figure 3: the fitted standard deviation, warp and flow of each case.

    `labels`, `scalars` and `gps` hold the name, the scalar and the fitted model of each
    case drawn. A case is one row.

    The first column draws the standard deviation of the scalar at the first image, as an
    image on the map with its own color scale below it. The second draws the warp at the
    first image, and the third the flow at the last image, each as the grid of the level
    sets of its two coordinates over the whole region: the lines where a coordinate is at
    one of equally spaced levels, so a square grid deformed within the plane. The grid of
    the flow is that of the first image, where the flow has carried it. Each panel is under
    the time of its image. Return the figure.
    """
    rows = len(scalars)
    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(
            # A little more than the rows, for the color scales below the first column.
            figsize=(3 * plot.PANEL_WIDTH, 1.3 * plot.PANEL_HEIGHT * rows),
            layout="constrained",
        )
        # Each row is drawn in the projection of its own case.
        grid = fig.add_gridspec(rows, 3)
        axes = np.empty((rows, 3), dtype=object)
        for row in range(rows):
            for column in range(3):
                proj = scalars[row].points.proj
                axes[row, column] = fig.add_subplot(grid[row, column], projection=proj)
        for row in range(rows):
            scalar = scalars[row]
            gp = gps[row]
            extent = plot.map_extent(scalar)
            times = scalar.points.T.unique().tolist()
            first_time = scalar.points.time_label(times[0])
            last_time = scalar.points.time_label(times[-1])

            sd = standard_deviation(gp, scalar)
            scale = plot.color_scale(sd)
            plot.draw_scalar(axes[row, 0], sd, times[0], extent, scale)
            # Below the map: beside it, it would stand between this map and the warp.
            colorbar = fig.colorbar(
                scale,
                ax=axes[row, 0],
                location="bottom",
                shrink=0.8,
                extend="both",
            )
            colorbar.set_label(f"Standard deviation ({scalar.units})")
            # The case's name, in bold on two lines, left of the row's y labels.
            axes[row, 0].text(
                -0.5,
                0.5,
                labels[row].replace(", ", "\n"),
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="semibold",
            )

            # Both grids start at the corner of the region, with the step that gives
            # GRID_LINES lines across its longer side. These depend on no time, so a line
            # of the flow is the same line of the first image at whatever time it is drawn.
            left, right, bottom, top = extent
            origin = [left, bottom]
            spacing = max(right - left, top - bottom) / (GRID_LINES + 1)

            # The warp is of the labels, which are the positions at the first image.
            coordinates = warp_coordinates(gp, scalar)
            plot.draw_grid(
                axes[row, 1],
                scalar.points,
                first_time,
                extent,
                coordinates,
                origin,
                spacing,
            )

            coordinates = flow_coordinates(gp, scalar)
            plot.draw_grid(
                axes[row, 2],
                scalar.points,
                last_time,
                extent,
                coordinates,
                origin,
                spacing,
            )
        # The names of the columns, in bold above the first row. The gap, in points, leaves
        # room for the line with the time.
        names = ["Standard deviation", "Warp", "Flow"]
        for ax, name in zip(axes[0], names):
            ax.set_title(name, fontsize=plot.STYLE["font.size"], fontweight="semibold", pad=14)
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        plt.close(fig)
    return fig


def write_fit(fit, pure):
    """Write the table of the fits, and draw the figures of the estimate and of the covariance.

    `fit` is the saved transport fit, and `pure` the saved pure fit of the same cases, or
    None when there is none. With it, every case has a second row in the table. Each
    case's model is rebuilt from the settings and the parameters saved with the fit.
    """
    chosen = fit["settings"]
    labels = []
    summaries = []
    scalars = []
    winds = []
    gps = []
    estimates = []
    for position in range(len(fit["cases"])):
        case = fit["cases"][position]
        fitted = fit["fitted"][position]
        key = fitted["key"]
        scalar, wind = fit["samples"][key]
        # The case's model, as the fit built it, with its fitted parameters.
        smoothness = shared.case_smoothness(case, chosen)
        time_lengthscale_hours = chosen["COVARIANCE"]["time_lengthscale_hours"]
        gp = shared.build_model(scalar, smoothness, time_lengthscale_hours, chosen)
        gp.load_state_dict(fit["models"][key])
        estimate = transport.VelocitySample(wind.points, fit["estimates"][key], wind.units)
        summary = {
            "label": shared.case_label(case),
            "time_lengthscale_hours": fitted["time_lengthscale_hours"],
            "space_lengthscale_km": fitted["space_lengthscale_km"],
            "noise_variance": fitted["noise_variance"],
            "rms": wind.speed().rms(),
            "rmse": shared.rmse(estimate, wind),
        }
        if pure is not None:
            summary["pure"] = pure["cases"][position]
        # The figures write the time above each panel, so they name a case without it.
        labels.append(shared.figure_label(case))
        summaries.append(summary)
        scalars.append(scalar)
        winds.append(wind)
        gps.append(gp)
        estimates.append(estimate)

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fit_table.tex").write_text(fit_table(summaries))
    fig = figure_estimate(labels, winds, estimates)
    fig.savefig(folder / "estimate.pdf")
    fig = figure_covariance(labels, scalars, gps)
    fig.savefig(folder / "covariance.pdf")
    print(f"wrote fit_table.tex, estimate.pdf and covariance.pdf in {folder}", flush=True)


# ----------------------------------------------------------------------------- comparison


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
    those of the wind. The blocks are in the order of the cases, as in the other figures,
    and the RMS of the data's wind on the common set is written beside each. A block has
    one lane for each method: the transport model, then TV-L1. A lane has one dot at the
    RMSE of each setting of its method, and the smallest RMSE of the lane is written left
    of its dot. The dots of TV-L1 darken as the attachment grows. The blocks share one
    axis, which starts at zero. Return the figure.
    """
    n_cases = len(summaries)
    n_lanes = len(summaries[0]["methods"])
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
            summary = summaries[row]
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
                labels[row].replace(", ", "\n"),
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


def write_comparison(fit, optical_flow):
    """Draw the figure of the comparison, from the saved transport fit and the saved TV-L1 fit.

    `optical_flow` holds the attachments of TV-L1 and, for each case of the fit, its RMSE
    on the common set with each attachment.
    """
    labels = []
    summaries = []
    for position in range(len(fit["cases"])):
        case = fit["cases"][position]
        key = shared.case_key(case)
        scalar, wind = fit["samples"][key]
        estimate = transport.VelocitySample(wind.points, fit["estimates"][key], wind.units)
        # Optical flow has an estimate at every image but the first, so the common set is
        # the wind from the second image on.
        n_times = len(wind.points.T.unique())
        later = range(1, n_times)
        truth = wind.frames(later)
        transport_rmse = shared.rmse(estimate.frames(later), truth)
        print(f"{key}: Transport, RMSE {transport_rmse:.2f}", flush=True)
        # The transport model, then TV-L1.
        methods = [
            {"name": "Transport", "settings": [], "rmse": [transport_rmse]},
            {
                "name": "TV-L1",
                "settings": optical_flow["attachments"],
                "rmse": optical_flow["cases"][position]["rmse"],
            },
        ]
        labels.append(shared.case_label(case))
        summaries.append({"rms": truth.speed().rms(), "methods": methods})

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_comparison(labels, summaries, wind.units)
    fig.savefig(folder / "comparison.pdf")
    print(f"wrote comparison.pdf in {folder}", flush=True)

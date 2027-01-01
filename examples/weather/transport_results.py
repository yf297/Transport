"""Write the table of the transport fits and draw their figures, from the saved fit.

    python examples/weather/transport_results.py

Nothing is fit here. The fit is the one `fit_transport.py` saved in the data's folder of
results/, and the script stops if there is none, or if it was not made with the settings
in settings.py. The cases are read as saved, for their wind, which gives the RMSE of the
saved estimate, and each case's model is rebuilt from its saved parameters. The table of
the fits (fit_table.tex), the figure of the estimate (estimate.pdf) and the figure of the
covariance (covariance.pdf) go to the data's folder of paper/generated. This needs no GPU.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

import settings
import shared
import transport
from transport import plot

# The line of the RMSE is a dark purple, and that of the pure transport model a light
# purple.
ERROR_LINE_COLOR = "#3d1785"
PURE_LINE_COLOR = "#a78bfa"
RMS_LINE_COLOR = "#8a8a8a"
# A dark ring marks, on those lines, the image at which the estimate is drawn.
RING_COLOR = "#2b2b2b"

# ----------------------------------------------------------------------------- table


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

    With the pure transport model, a case has a second row, its fit with the lengthscale
    of time fixed at infinity. The lower RMSE of the two is then in bold, and a line
    divides the cases.
    """
    head = [
        "Case",
        "$\\hat l_0$",
        "$\\hat\\tau^2$",
        "RMS",
        "RMSE",
    ]
    align = "lcccc"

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
            power_of_ten(pure["noise_variance"]),
            "",
            pure_rmse,
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return shared.tabular(align, head, "\n".join(rows))


# ----------------------------------------------------------------------------- figure


def rms_at_images(speed):
    """Return the RMS of a speed at every image, as a list."""
    n_times = len(speed.points.T.unique())
    curve = []
    for frame in range(n_times):
        curve.append(speed.frames(frame).rms())
    return curve


def error_curves(winds, estimates, pure_estimates):
    """Return the RMS of each wind and the RMSE of each estimate at every image, and a top.

    The lists hold one curve per case: the RMS of the data's wind, the RMSE of the estimate
    and the RMSE of the pure transport model's estimate, which is empty when that model was
    not fit. The top is a little above every curve, for the panels to share.
    """
    wind_curves = []
    curves = []
    for wind, estimate in zip(winds, estimates):
        error = estimate - wind
        wind_curves.append(rms_at_images(wind.speed()))
        curves.append(rms_at_images(error.speed()))
    pure_curves = []
    if pure_estimates is not None:
        for wind, pure_estimate in zip(winds, pure_estimates):
            pure_error = pure_estimate - wind
            pure_curves.append(rms_at_images(pure_error.speed()))
    top = 1.1 * np.max(wind_curves + curves + pure_curves)
    return wind_curves, curves, pure_curves, top


def draw_errors(ax, hours, middle, wind_curve, curve, pure_curve, top, units):
    """Draw the RMS of the wind and the RMSE of the estimates at every image, as lines.

    `hours` are the clock times of the images and `middle` the position of the middle one,
    which a ring marks on every line. `pure_curve` is None when the pure transport model
    was not fit. The axis runs from zero to `top`.
    """
    marked = [wind_curve, curve]
    ax.plot(
        hours,
        wind_curve,
        color=RMS_LINE_COLOR,
        linewidth=1.3,
        marker=".",
        label=f"RMS of the {shared.DATA_NAME} wind",
    )
    if pure_curve is not None:
        ax.plot(
            hours,
            pure_curve,
            color=PURE_LINE_COLOR,
            linewidth=1.3,
            linestyle="--",
            marker=".",
            label="RMSE, pure transport",
        )
        marked.append(pure_curve)
    ax.plot(
        hours,
        curve,
        color=ERROR_LINE_COLOR,
        linewidth=1.3,
        marker=".",
        label="RMSE of the estimate",
    )
    for line in marked:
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


def whole_field(gp, scalar, time):
    """Return the estimate of the fitted model at `time` on the grid of the scalar."""
    inside = scalar.points.T == time
    n_y = scalar.points.grid[1]
    n_x = scalar.points.grid[2]
    frame = scalar.points.replace(scalar.points.TXY[inside], (1, n_y, n_x))
    return gp.flow.velocity(frame)


def figure_estimate(labels, scalars, winds, gps, estimates, pure_estimates):
    """Draw Figure 2: the wind and the estimate of each case at its middle image, and more.

    `labels`, `scalars`, `winds`, `gps`, `estimates` and `pure_estimates` hold the name,
    the scalar, the data's wind, the fitted model, the estimate and the estimate of the
    pure transport model of each case drawn. A case is one row.

    The first column draws the data's wind at the middle image, under its time, and the
    second the estimate there, in orange. Their arrows are at the same places, and a key
    above the first panel gives their length.

    The third column depends on the wind. When it is on a grid, as the HRRR wind is, the
    estimate at its points is already the whole field, and the column draws the RMSE of
    the estimate at every image: the RMSE of the pure transport model is a dashed line,
    and `pure_estimates` is None when that model was not fit, a gray line is the RMS of
    the data's wind, and a ring marks the middle image on every line. The panels share one
    range, and the legend is below them, clear of the lines. When the wind is on scattered
    points, as the derived motion winds are, the column draws the estimate at the middle
    image on the grid of the scalar instead, the whole field. Return the figure.
    """
    rows = len(winds)
    # The wind is on a grid or scattered, the same for every case of a data set.
    scattered = winds[0].points.grid is None
    height = plot.PANEL_HEIGHT * rows
    if not scattered:
        wind_curves, curves, pure_curves, top = error_curves(winds, estimates, pure_estimates)
        # A little more for the legend below.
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
                shared.TRANSPORT_COLOR,
            )
            axes[row, 1] = ax

            if scattered:
                ax = fig.add_subplot(grid[row, 2], projection=points.proj)
                field = whole_field(gps[row], scalars[row], times[middle])
                plot.draw_velocity(ax, field, times[middle], extent, shared.TRANSPORT_COLOR)
            else:
                ax = fig.add_subplot(grid[row, 2])
                # The clock times of this case's images.
                hours = []
                for time in times:
                    hours.append(points.time_label(time).replace(" UTC", ""))
                pure_curve = None
                if pure_estimates is not None:
                    pure_curve = pure_curves[row]
                draw_errors(
                    ax,
                    hours,
                    middle,
                    wind_curves[row],
                    curves[row],
                    pure_curve,
                    top,
                    winds[row].units,
                )
            axes[row, 2] = ax
        # The names of the columns of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        names = [f"{shared.DATA_NAME} wind", "Transport estimate"]
        if scattered:
            names = [f"{shared.DATA_NAME} wind", "Estimate at its points", "Estimate everywhere"]
        for ax, name in zip(axes[0], names):
            ax.set_title(name, fontsize=plot.STYLE["font.size"], fontweight="semibold", pad=14)
        # Labels only on the outer edges of the maps. The times of the images stay on every
        # line panel, as they are the case's own.
        maps = axes[:, :2]
        if scattered:
            maps = axes
        for ax in maps[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in maps[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        if not scattered:
            axes[-1, 2].set_xlabel("Time (UTC)")
            # One legend for the line panels, below them. Every one has the same lines, so
            # the last one gives the legend.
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
    """Return the warp, less its affine part, at the grid of the first image, `(n_y, n_x, 2)`.

    The warp is fit by an affine map of the positions of the first image, by least
    squares, and that map is taken out of it. What remains is the deformation beyond a
    uniform stretch, rotation and shear, and the scaling brings it back to the units of the
    points, so that the identity warp gives the positions themselves.
    """
    scaling = gp.flow.scaling
    first = scalar.frames(0).points
    XY = scaling(first.TXY)[:, 1:]
    with torch.no_grad():
        warped = gp.warp(XY)
    # The affine map `warped = XY @ matrix + offset` nearest the warp, by least squares.
    ones = torch.ones(len(XY), 1)
    fit = torch.linalg.lstsq(torch.cat((XY, ones), dim=-1), warped).solution
    matrix = fit[:2]
    offset = fit[2]
    deformed = torch.linalg.solve(matrix.T, (warped - offset).T).T
    coordinates = scaling.center + scaling.length_scale * deformed
    return coordinates.unflatten(0, first.grid[1:])


def figure_covariance(labels, scalars, gps):
    """Draw Figure 3: the fitted standard deviation and warp of each case.

    `labels`, `scalars` and `gps` hold the name, the scalar and the fitted model of each
    case drawn. A case is one column.

    The first row draws the standard deviation of the scalar at the first image, as an
    image on the map with its own color scale below it, under the time. The second row
    draws the warp as a curvilinear grid over the whole region: the lines where each
    coordinate of the warp, less its affine part, is at one of evenly spaced levels, so a
    square grid twisted within the plane. Return the figure.
    """
    columns = len(scalars)
    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(
            # Two rows of panels, and a little more for the color scales below the first.
            figsize=(plot.PANEL_WIDTH * columns, 2.3 * plot.PANEL_HEIGHT),
            layout="constrained",
        )
        grid = fig.add_gridspec(2, columns)
        axes = np.empty((2, columns), dtype=object)
        for col in range(columns):
            proj = scalars[col].points.proj
            axes[0, col] = fig.add_subplot(grid[0, col], projection=proj)
            axes[1, col] = fig.add_subplot(grid[1, col], projection=proj)
        for col in range(columns):
            scalar = scalars[col]
            gp = gps[col]
            extent = plot.map_extent(scalar)
            times = scalar.points.T.unique().tolist()

            sd = standard_deviation(gp, scalar)
            scale = plot.color_scale(sd)
            plot.draw_scalar(axes[0, col], sd, times[0], extent, scale)
            # Below the map: beside it, with its label, it would take a third of the
            # column from the maps of both rows.
            colorbar = fig.colorbar(
                scale,
                ax=axes[0, col],
                location="bottom",
                shrink=0.8,
                extend="both",
            )
            colorbar.set_label(f"Standard deviation ({scalar.units})")
            # The case's name, in bold on two lines. The gap, in points, leaves room for
            # the line with the time.
            axes[0, col].set_title(
                labels[col].replace(", ", "\n"),
                fontsize=plot.STYLE["font.size"],
                fontweight="semibold",
                pad=14,
            )

            # Under no label: the caption says what the grid is.
            coordinates = warp_coordinates(gp, scalar)
            plot.draw_grid(axes[1, col], scalar.points, "", extent, coordinates)
        # Labels only on the outer edges.
        for ax in axes[0]:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        plt.close(fig)
    return fig


# ----------------------------------------------------------------------------- results


def results():
    """Read the saved fit, write the table of the fits and draw the figures."""
    fit, saved = shared.load_fit("transport", shared.transport_settings())
    samples = shared.read_cases()

    labels = shared.case_labels()
    summaries = []
    scalars = []
    winds = []
    gps = []
    estimates = []
    pure_estimates = []
    # The saved fit has the cases of settings.py, in their order.
    for label, case, fitted in zip(labels, settings.CASES, fit["cases"]):
        key = fitted["key"]
        scalar, wind = samples[key]
        # The case's model, as settings.py builds it, with its fitted parameters.
        smoothness = shared.case_smoothness(case)
        gp = shared.build_model(scalar, smoothness, settings.MODEL["time_lengthscale_hours"])
        gp.load_state_dict(saved["models"][key])
        estimate = transport.VelocitySample(wind.points, saved["estimates"][key], wind.units)
        summary = {
            "label": label,
            "time_lengthscale_hours": fitted["time_lengthscale_hours"],
            "noise_variance": fitted["noise_variance"],
            "rms": wind.speed().rms(),
            "rmse": shared.rmse(estimate, wind),
        }
        if settings.PURE:
            pure_values = saved["pure_estimates"][key]
            pure_estimate = transport.VelocitySample(wind.points, pure_values, wind.units)
            summary["pure"] = {
                "noise_variance": fitted["pure"]["noise_variance"],
                "rmse": shared.rmse(pure_estimate, wind),
            }
            pure_estimates.append(pure_estimate)
        summaries.append(summary)
        scalars.append(scalar)
        winds.append(wind)
        gps.append(gp)
        estimates.append(estimate)
    if not settings.PURE:
        pure_estimates = None

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    # The figures write the time above each panel, so they name a case without it.
    figure_labels = shared.figure_labels()
    (folder / "fit_table.tex").write_text(fit_table(summaries))
    fig = figure_estimate(figure_labels, scalars, winds, gps, estimates, pure_estimates)
    fig.savefig(folder / "estimate.pdf")
    fig = figure_covariance(figure_labels, scalars, gps)
    fig.savefig(folder / "covariance.pdf")
    print(f"wrote fit_table.tex, estimate.pdf and covariance.pdf in {folder}", flush=True)


if __name__ == "__main__":
    results()

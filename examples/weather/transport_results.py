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
# The deformation grid of the warp has this many lines each way, of this many points.
GRID_LINES = 15
GRID_POINTS = 100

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
        "$\\hat{\\tilde l}$",
        "$\\hat{\\tilde l}_0$",
        "$\\hat\\tau^2$",
        "RMS",
        "RMSE",
    ]
    align = "lcccccc"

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
            f"{s['rough_lengthscale_km']:.0f}",
            f"{s['rough_time_lengthscale_hours']:.1f}",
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
            f"{pure['rough_lengthscale_km']:.0f}",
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


def figure_estimate(labels, winds, estimates, pure_estimates):
    """Draw Figure 2: the estimate of each case at its middle image, and its RMSE at every image.

    `labels`, `winds`, `estimates` and `pure_estimates` hold the name, the data's wind, the
    estimate and the estimate of the pure transport model of each case drawn. A case is
    one column.

    The first row draws the estimate at the middle image, under its time, as the data's wind
    is drawn in Figure 1 but in orange. Its arrows are at the places of those of Figure 1,
    and a key above the first panel gives their length.

    The second row draws the RMSE of the estimate at every image. The RMSE of the pure
    transport model is a dashed line, and `pure_estimates` is None when that model was not
    fit. A gray line is the RMS of the data's wind at every image. A ring marks the middle
    image on every line. The panels share one axis, and the legend is below them, clear of
    the lines. Return the figure.
    """
    columns = len(winds)

    # The RMS of each case's wind at each image, and the RMSE of its two estimates.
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

    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(
            # Two rows of panels, and a little more for the legend below.
            figsize=(plot.PANEL_WIDTH * columns, 2.15 * plot.PANEL_HEIGHT),
            layout="constrained",
        )
        # The first row holds maps and the second does not, so each panel is made alone.
        grid = fig.add_gridspec(2, columns)
        for col in range(columns):
            points = winds[col].points
            times = points.T.unique().tolist()
            middle = len(times) // 2

            ax = fig.add_subplot(grid[0, col], projection=points.proj)
            extent = plot.map_extent(winds[col])
            arrows = plot.draw_velocity(
                ax,
                estimates[col],
                times[middle],
                extent,
                shared.TRANSPORT_COLOR,
            )
            if col == 0:
                plot.draw_key(ax, arrows, winds[col].units)
            # The case's name, in bold on two lines as in Figure 1. The gap, in points,
            # leaves room for the line with the time.
            ax.set_title(
                labels[col].replace(", ", "\n"),
                fontsize=plot.STYLE["font.size"],
                fontweight="semibold",
                pad=14,
            )
            if col > 0:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)

            ax = fig.add_subplot(grid[1, col])
            # The clock times of this case's images.
            hours = []
            for time in times:
                hours.append(points.time_label(time).replace(" UTC", ""))
            marked = [wind_curves[col], curves[col]]
            ax.plot(
                hours,
                wind_curves[col],
                color=RMS_LINE_COLOR,
                linewidth=1.3,
                marker=".",
                label=f"RMS of the {shared.DATA_NAME} wind",
            )
            if pure_estimates is not None:
                ax.plot(
                    hours,
                    pure_curves[col],
                    color=PURE_LINE_COLOR,
                    linewidth=1.3,
                    linestyle="--",
                    marker=".",
                    label="RMSE, pure transport",
                )
                marked.append(pure_curves[col])
            ax.plot(
                hours,
                curves[col],
                color=ERROR_LINE_COLOR,
                linewidth=1.3,
                marker=".",
                label="RMSE of the estimate",
            )
            # A ring around the middle image on every line.
            for curve in marked:
                ax.plot(
                    [hours[middle]],
                    [curve[middle]],
                    "o",
                    markersize=6.5,
                    markerfacecolor="none",
                    markeredgecolor=RING_COLOR,
                    markeredgewidth=0.9,
                )
            ax.set_ylim(0, top)
            ax.set_xlabel("Time (UTC)")
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(winds[0].units)
            else:
                ax.tick_params(labelleft=False)
        # One legend for the panels of the second row, below them. Every one of those
        # panels has the same lines, so the last one gives the legend.
        handles, names = ax.get_legend_handles_labels()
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


def warp_grid(gp, scalar):
    """Return the lines of a grid after the warp less its affine part, and the lengthscales.

    The warp is fit by an affine map of the positions of the first image, by least
    squares. The map's singular values are its stretch along two directions, and the
    kernel's lengthscale of 1 in warped labels is then a lengthscale of the scalar along
    each: the first value returned, `(2,)` in the units of the points.

    The second is the grid: `GRID_LINES` lines along x and along y, each of `GRID_POINTS`
    points, on the region of the scalar. Each is warped as the labels are, the affine map
    is taken out, and the scaling brings it back to the units of the points, so the lines
    `(2 * GRID_LINES, GRID_POINTS, 2)` draw the deformation beyond the uniform stretch.
    """
    scaling = gp.flow.scaling
    XY = scaling(scalar.frames(0).points.TXY)[:, 1:]
    with torch.no_grad():
        warped = gp.warp(XY)
    # The affine map `warped = XY @ matrix + offset` nearest the warp, by least squares.
    ones = torch.ones(len(XY), 1)
    fit = torch.linalg.lstsq(torch.cat((XY, ones), dim=-1), warped).solution
    matrix = fit[:2]
    offset = fit[2]
    stretch = torch.linalg.svdvals(matrix)
    lengthscales = scaling.length_scale / stretch

    lower = XY.amin(dim=0)
    upper = XY.amax(dim=0)
    x = torch.linspace(lower[0], upper[0], GRID_LINES)
    y = torch.linspace(lower[1], upper[1], GRID_LINES)
    along_x = torch.linspace(lower[0], upper[0], GRID_POINTS)
    along_y = torch.linspace(lower[1], upper[1], GRID_POINTS)
    lines = []
    for value in y:
        lines.append(torch.stack((along_x, value.expand(GRID_POINTS)), dim=-1))
    for value in x:
        lines.append(torch.stack((value.expand(GRID_POINTS), along_y), dim=-1))
    grid = torch.stack(lines, dim=0)
    with torch.no_grad():
        warped = gp.warp(grid.flatten(0, 1))
    deformed = torch.linalg.solve(matrix.T, (warped - offset).T).T
    deformed = deformed.unflatten(0, grid.shape[:2])
    return lengthscales, scaling.center + scaling.length_scale * deformed


def figure_covariance(labels, scalars, gps):
    """Draw Figure 3: the fitted standard deviation and warp of each case.

    `labels`, `scalars` and `gps` hold the name, the scalar and the fitted model of each
    case drawn. A case is one column.

    The first row draws the standard deviation of the scalar at the first image, as an
    image on the map with its own color scale, under the time. The second row draws the
    warp as a deformation grid: a regular grid over the region, drawn where the warp takes
    it once its uniform stretch is taken out, under the two lengthscales that stretch
    gives. Return the figure.
    """
    columns = len(scalars)
    with matplotlib.rc_context(plot.STYLE):
        fig = plt.figure(
            figsize=(plot.PANEL_WIDTH * columns, 2 * plot.PANEL_HEIGHT),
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
            colorbar = fig.colorbar(scale, ax=axes[0, col], shrink=0.8, extend="both")
            colorbar.set_label(f"Standard deviation ({scalar.units})")
            # The case's name, in bold on two lines as in Figure 1. The gap, in points,
            # leaves room for the line with the time.
            axes[0, col].set_title(
                labels[col].replace(", ", "\n"),
                fontsize=plot.STYLE["font.size"],
                fontweight="semibold",
                pad=14,
            )

            lengthscales, lines = warp_grid(gp, scalar)
            label = f"Warp, lengthscales {lengthscales[0]:.3g} and {lengthscales[1]:.3g}"
            if scalar.points.length_units == "m":
                short = lengthscales[0] / transport.KM
                long = lengthscales[1] / transport.KM
                label = f"Warp, lengthscales {short:.0f} and {long:.0f} km"
            plot.draw_grid(axes[1, col], scalar.points, label, extent, lines)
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
        gp = shared.build_model(
            scalar,
            settings.MODEL["time_lengthscale_hours"],
            settings.MODEL["rough_time_lengthscale_hours"],
        )
        gp.load_state_dict(saved["models"][key])
        estimate = transport.VelocitySample(wind.points, saved["estimates"][key], wind.units)
        summary = {
            "label": label,
            "time_lengthscale_hours": fitted["time_lengthscale_hours"],
            "rough_lengthscale_km": fitted["rough_lengthscale_km"],
            "rough_time_lengthscale_hours": fitted["rough_time_lengthscale_hours"],
            "noise_variance": fitted["noise_variance"],
            "rms": wind.speed().rms(),
            "rmse": shared.rmse(estimate, wind),
        }
        if settings.PURE:
            pure_values = saved["pure_estimates"][key]
            pure_estimate = transport.VelocitySample(wind.points, pure_values, wind.units)
            summary["pure"] = {
                "rough_lengthscale_km": fitted["pure"]["rough_lengthscale_km"],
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
    (folder / "fit_table.tex").write_text(fit_table(summaries))
    fig = figure_estimate(labels, winds, estimates, pure_estimates)
    fig.savefig(folder / "estimate.pdf")
    fig = figure_covariance(labels, scalars, gps)
    fig.savefig(folder / "covariance.pdf")
    print(f"wrote fit_table.tex, estimate.pdf and covariance.pdf in {folder}", flush=True)


if __name__ == "__main__":
    results()

"""Write the table of the transport fits and draw the figure of the estimate, from the saved fit.

    python examples/hrrr/transport_results.py

Nothing is fit here. The fit is the one `fit_transport.py` saved in results/hrrr, and the
script stops if there is none, or if it was not made with the settings in settings.py.
Each case is loaded again for its HRRR wind, which gives the RMSE of the saved estimate.
The table of the fits (fit_table.tex) and the figure of the estimate (estimate.pdf) go to
paper/generated/hrrr, and the table is also printed. This needs no GPU.
"""

import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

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


def significant(value, digits):
    """Return the value with `digits` significant digits, without an exponent."""
    if value == 0:
        return "0"
    power = math.floor(math.log10(abs(value)))
    decimals = max(digits - 1 - power, 0)
    return f"{value:.{decimals}f}"


def physical(value):
    """Return the value with three significant digits, as a power of ten when very small."""
    if value == 0:
        return "0"
    power = math.floor(math.log10(abs(value)))
    if -3 <= power < 4:
        return significant(value, 3)
    return power_of_ten(value)


def power_of_ten(value):
    """Return the value as a number times a power of ten, with the exponent in small type."""
    power = math.floor(math.log10(abs(value)))
    mantissa = value / 10.0**power
    return f"${mantissa:.2f} \\cdot 10^{{\\scriptscriptstyle {power}}}$"


def _bold(text):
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
        "$\\hat\\sigma^2$",
        "$\\hat l_0$",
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
                rmse = _bold(rmse)
            else:
                pure_rmse = _bold(pure_rmse)
        if with_pure and i > 0:
            rows.append("\\midrule")
        cells = [
            s["label"],
            physical(s["variance"]),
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
            physical(pure["variance"]),
            "$\\infty$",
            power_of_ten(pure["noise_variance"]),
            "",
            pure_rmse,
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return shared.tabular(align, head, "\n".join(rows))


def print_fit_table(summaries):
    """Print the table of the fits as plain text, to read in the terminal.

    It has the numbers of `fit_table`, with the two fits of a case named full and pure. A
    star marks the lower RMSE of a case, where the paper's table has it in bold. Without
    the pure transport model, a case has only its full row.
    """
    head = [
        "case",
        "fit",
        "variance",
        "l0 (h)",
        "noise",
        "RMS",
        "RMSE",
    ]
    rows = [head]
    for s in summaries:
        with_pure = "pure" in s
        star = ""
        if with_pure:
            pure = s["pure"]
            pure_star = " *"
            if s["rmse"] < pure["rmse"]:
                star = " *"
                pure_star = ""
        cells = [
            s["label"],
            "full",
            significant(s["variance"], 3),
            f"{s['time_lengthscale_hours']:.1f}",
            significant(s["noise_variance"], 3),
            f"{s['rms']:.2f}",
            f"{s['rmse']:.2f}{star}",
        ]
        rows.append(cells)
        if not with_pure:
            continue
        cells = [
            "",
            "pure",
            significant(pure["variance"], 3),
            "inf",
            significant(pure["noise_variance"], 3),
            "",
            f"{pure['rmse']:.2f}{pure_star}",
        ]
        rows.append(cells)
    shared.print_rows(rows)


# ----------------------------------------------------------------------------- figure


def rms_at_images(speed):
    """Return the RMS of a speed at every image, as a list."""
    n_times = len(speed.points.T.unique())
    curve = []
    for frame in range(n_times):
        curve.append(speed.frames(frame).rms())
    return curve


def figure_estimate(labels, scalars, winds, estimates, pure_estimates):
    """Draw Figure 2: the estimate of each case at its middle image, and its RMSE at every image.

    `labels`, `scalars`, `winds`, `estimates` and `pure_estimates` hold the name, the
    scalar, the HRRR wind, the estimate and the estimate of the pure transport model of
    each case drawn. A case is one column.

    The first row draws the scalar at the middle image, under its time, with the estimate
    over it in orange. Its arrows are at the places of those of Figure 1, and a key above
    the last panel gives their length.

    The second row draws the RMSE of the estimate at every image. The RMSE of the pure
    transport model is a dashed line, and `pure_estimates` is None when that model was not
    fit. A gray line is the RMS of the HRRR wind at every image. A ring marks the middle
    image on every line. The panels share one axis, and the legend is below them, clear of
    the lines. Return the figure.
    """
    columns = len(winds)

    # The RMS of each case's HRRR wind at each image, and the RMSE of its two estimates.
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
            scalar = scalars[col]
            points = winds[col].points
            times = points.T.unique().tolist()
            middle = len(times) // 2

            ax = fig.add_subplot(grid[0, col], projection=scalar.points.proj)
            extent = plot.map_extent(scalar)
            scale = plot.band_scale(scalar)
            plot.draw_scalar_bands(ax, scalar, times[middle], extent, scale)
            arrows = plot.draw_velocity_over(
                ax,
                estimates[col],
                times[middle],
                shared.TRANSPORT_COLOR,
            )
            if col == columns - 1:
                plot.draw_key(ax, arrows, winds[col].units)
            # The case's name, in bold as in Figure 1. The gap, in points, leaves room for
            # the line with the time.
            ax.set_title(
                f"Case {labels[col]}",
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
                label="RMS of the HRRR wind",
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


# ----------------------------------------------------------------------------- results


def results():
    """Read the saved fit, write the table of the fits and draw the figure of the estimate."""
    fit, saved = shared.load_fit("transport", shared.transport_settings())

    labels = shared.case_labels()
    summaries = []
    scalars = []
    winds = []
    estimates = []
    pure_estimates = []
    # The saved fit has the cases of settings.py, in their order.
    for label, case, fitted in zip(labels, settings.CASES, fit["cases"]):
        key = fitted["key"]
        scalar, wind = shared.load_case(case)
        estimate = transport.VelocitySample(wind.points, saved["estimates"][key], wind.units)
        summary = {
            "label": label,
            "variance": fitted["variance"],
            "time_lengthscale_hours": fitted["time_lengthscale_hours"],
            "noise_variance": fitted["noise_variance"],
            "rms": wind.speed().rms(),
            "rmse": shared.rmse(estimate, wind),
        }
        if settings.PURE:
            pure_values = saved["pure_estimates"][key]
            pure_estimate = transport.VelocitySample(wind.points, pure_values, wind.units)
            summary["pure"] = {
                "variance": fitted["pure"]["variance"],
                "noise_variance": fitted["pure"]["noise_variance"],
                "rmse": shared.rmse(pure_estimate, wind),
            }
            pure_estimates.append(pure_estimate)
        summaries.append(summary)
        scalars.append(scalar)
        winds.append(wind)
        estimates.append(estimate)
    if not settings.PURE:
        pure_estimates = None

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fit_table.tex").write_text(fit_table(summaries))
    fig = figure_estimate(labels, scalars, winds, estimates, pure_estimates)
    fig.savefig(folder / "estimate.pdf")
    print(f"wrote fit_table.tex and estimate.pdf in {folder}", flush=True)
    print_fit_table(summaries)


if __name__ == "__main__":
    results()

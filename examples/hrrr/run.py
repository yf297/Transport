"""Fit the HRRR cases, save their results and write them into the paper.

    python examples/hrrr/run.py               fit the cases
    python examples/hrrr/run.py --no-drift    fit the cases, without the drift model
    python examples/hrrr/run.py --look        look at the cases without fitting them

The cases and every setting are in settings.py. The results go to results/hrrr, and
`write.py` then writes the numbers, tables and figures of the paper's HRRR section from
them.

With --look nothing is fit, which takes seconds. It prints the RMS and the maximum of each
case's wind, and writes only the figure of the cases, without its column of the estimate,
and the table of the cases into the paper, so that a day can be judged before it is fit.
The rest of the section keeps the last fit until the next run.

With --no-drift the drift model is left out, so the comparison is between optical flow and
the transport model, wherever optical flow has an estimate.
"""

import argparse
import json
import math

import matplotlib
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

import settings
import transport
import write
from transport import HOUR, KM, plot

SCALAR_NAMES = {"water_vapor": "Water vapor", "dewpoint": "Dew point"}
# The estimate is drawn as bright orange arrows, and the HRRR wind as the cyan ones of the
# package. The line of the RMSE is a dark purple.
ESTIMATE_COLOR = "#fb923c"
ERROR_LINE_COLOR = "#3d1785"
# The scatter figure draws this many points of each case. A method's line goes through its
# median in this many bins of the HRRR speed, and leaves out the bins with fewer points
# than the minimum.
SCATTER_DOTS = 500
SCATTER_BINS = 8
SCATTER_BIN_MINIMUM = 8


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20_0600_500mb."""
    date = case["date"]
    key = f"{date[:10]}_{date[11:13]}{date[14:16]}_{case['level']}mb"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


# ----------------------------------------------------------------------------- fits


def fit_transport(scalar, wind):
    """Fit the transport model to one case.

    Return (estimate, model): the estimated wind at the points of `wind`, and the fitted
    values the paper uses.
    """
    torch.manual_seed(settings.SEED)
    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **settings.FLOW)
    gp = transport.TransportGP(
        flow=flow,
        smoothness=settings.MODEL["smoothness"],
        mean=scalar.mean(),
        variance=scalar.variance(),
        lengthscale=settings.MODEL["lengthscale_km"] * KM,
        time_lengthscale=settings.MODEL["time_lengthscale_hours"] * HOUR,
        noise_variance=settings.MODEL["noise_fraction"] * scalar.variance(),
        lengthscale_per_side=settings.MODEL["lengthscale_per_side"],
    )
    transport.fit_scalar(gp, scalar, reference=wind, device=settings.DEVICE, **settings.FIT)
    estimate = flow.velocity_sample(wind.points, device=settings.DEVICE)

    first_block = flow.blocks[0]
    linear_layers = [layer for layer in first_block if isinstance(layer, torch.nn.Linear)]
    model = {
        "variance": float(gp.variance),
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "noise_variance": float(gp.noise_variance),
        "smoothness": settings.MODEL["smoothness"],
        "lengthscale_per_side": settings.MODEL["lengthscale_per_side"],
        "min_time_lengthscale_hours": transport.gp._MIN_TIME_LENGTHSCALE / HOUR,
        "n_blocks": len(flow.blocks),
        "hidden": linear_layers[0].out_features,
        "depth": len(linear_layers) - 1,
        "limit": flow.limit,
    }
    return estimate, model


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


def load_case(case):
    """Load the scalar and the wind of one case, and print how fast the wind is.

    Return them with the case's name, time and region, as a dictionary.
    """
    name = case_key(case)
    side = case.get("side", settings.SIDE)
    scalar, wind = transport.hrrr.load(
        date=case["date"],
        hours=settings.HOURS,
        level=case["level"],
        center=case["center"],
        side=side,
        factor=settings.FACTOR,
        variable=settings.VARIABLE,
    )
    speed = wind.speed()
    rms = speed.rms()
    highest = speed.values.max().item()
    print(f"{name}: wind RMS {rms:.2f}, maximum {highest:.2f} {wind.units}", flush=True)
    return {
        "key": name,
        "date": case["date"],
        "level": case["level"],
        "place": case.get("place"),
        "center": list(case["center"]),
        "side_km": side,
        "scalar": scalar,
        "wind": wind,
    }


def fit_case(data, with_drift):
    """Fit the transport model and the baselines to one loaded case.

    The drift model is fit only if `with_drift`. Return the case with the estimates and
    the fitted values added to it.
    """
    name = data["key"]
    scalar = data["scalar"]
    wind = data["wind"]

    print(f"{name}: transport model", flush=True)
    estimate, model = fit_transport(scalar, wind)
    data["estimate"] = estimate
    data["model"] = model
    if with_drift:
        print(f"{name}: drift model", flush=True)
        drift, drift_info = fit_drift(scalar)
        data["drift"] = drift
        data["drift_info"] = drift_info
    # Optical flow comes last, because its attachment is chosen on the common set, which
    # the drift model sets.
    fit_optical_flow(data)
    return data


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
        rmse = _rmse(estimates["of"] - truth)
        print(f"{data['key']}: TV-L1 with attachment {attachment:g}, RMSE {rmse:.2f}", flush=True)
        if rmse < lowest:
            lowest = rmse
            data["optical_flow"] = optical_flow.velocity
            data["attachment"] = attachment


# ----------------------------------------------------------------------------- summary


def _rmse(error):
    """Return sqrt(mean |error|^2) over the rows of an `(n, 2)` array."""
    return float(np.sqrt((error**2).sum(axis=1).mean()))


def describe(data):
    """Return the numbers the paper uses for the data of one case, which need no fit."""
    wind = data["wind"]
    speed = wind.speed().values.numpy()
    XY = wind.points.XY.numpy() / KM
    times = np.unique(wind.points.T.numpy())
    labels = [wind.points.time_label(time) for time in times]
    return {
        "key": data["key"],
        "date": data["date"][:10],
        "level": data["level"],
        "place": data["place"],
        "center": data["center"],
        "side_km": data["side_km"],
        "first_time": labels[0].replace(" UTC", ""),
        "last_time": labels[-1].replace(" UTC", ""),
        "n_times": len(times),
        "grid": list(wind.points.grid),
        "spacing_km": float(abs(XY[1, 0] - XY[0, 0])),
        "n_points": len(speed),
        "scalar_units": data["scalar"].units,
        "wind_units": wind.units,
        "rms": float(np.sqrt((speed**2).mean())),
    }


def common_winds(result):
    """Return the common set of one fitted case, and the winds on it.

    The common set is where every method has an estimate: the window centers of the drift
    model, or without it the points of optical flow. The winds are `(n, 2)` arrays: the
    HRRR wind, and the estimates of the methods under their keys in `write.METHODS`.
    """
    with_drift = "drift" in result
    common = result["optical_flow"].points
    if with_drift:
        common = result["drift"].points
    truth = result["wind"].at(common).values.numpy()
    estimates = {
        "tr": result["estimate"].at(common).values.numpy(),
        "of": result["optical_flow"].at(common).values.numpy(),
    }
    if with_drift:
        estimates["drift"] = result["drift"].values.numpy()
    return common, truth, estimates


def common_speeds(result):
    """Return the speed of each wind at every point of the common set of one fitted case.

    The result has one array per wind: "hrrr" for the HRRR wind, and each method's key for
    its estimate.
    """
    common, truth, estimates = common_winds(result)
    speeds = {"hrrr": np.hypot(truth[:, 0], truth[:, 1])}
    for key, values in estimates.items():
        speeds[key] = np.hypot(values[:, 0], values[:, 1])
    return speeds


def summarize(result):
    """Return the numbers the paper uses for one fitted case, as plain Python values."""
    wind = result["wind"]
    truth = wind.values.numpy()
    error = result["estimate"].at(wind.points).values.numpy() - truth

    with_drift = "drift" in result
    common, truth_common, estimates_common = common_winds(result)
    common_rmse = {}
    for key, values in estimates_common.items():
        common_rmse[key] = _rmse(values - truth_common)

    model = result["model"]
    summary = describe(result)
    summary["rmse"] = _rmse(error)
    summary["sigma"] = model["variance"] ** 0.5
    summary["time_lengthscale_hours"] = model["time_lengthscale_hours"]
    summary["noise_variance"] = model["noise_variance"]
    summary["model"] = model
    if with_drift:
        summary["drift_info"] = result["drift_info"]
    summary["common_grid"] = list(common.grid)
    summary["n_common"] = len(truth_common)
    summary["rms_common"] = _rmse(truth_common)
    summary["common_rmse"] = common_rmse
    summary["attachment"] = result["attachment"]
    return summary


# ----------------------------------------------------------------------------- figures


def draw_wind(ax, wind, time, extent, high, color):
    """Draw a wind at `time` as arrows of this color, under the time and the scale arrow."""
    plot._map(ax, wind.points.proj, extent)
    XY, UV = plot._frame(wind, time)
    rows = plot._arrow_rows(XY, wind.points.grid, extent)
    arrows = plot._draw_arrows(ax, XY[rows], UV[rows], extent, high, color)
    plot._draw_key(ax, arrows, extent, high, wind.units)
    ax.text(0, plot._TITLE_HEIGHT, wind.points.time_label(time), transform=ax.transAxes)


def figure_cases(summaries, fields, estimates, path):
    """Draw Figure 1: one row per case, the scalar at two images, the wind and its estimate.

    `summaries` and `fields` hold every case, the first with its labels and the second as
    (scalar, wind), and the cases drawn are those of FIGURE_CASES. `estimates` holds the
    estimate of each case drawn, in their order. It is None when nothing was fit, and the
    column of the estimate is then left out. The scalar is drawn at the first and last
    image, and the HRRR wind and the estimate at the middle image, the estimate in orange.
    Every panel of arrows has the same scale, which comes from the HRRR winds of all the
    cases drawn.
    """
    labels = [summaries[position]["tag"] for position in settings.FIGURE_CASES]
    fields = [fields[position] for position in settings.FIGURE_CASES]
    rows = len(fields)
    columns = 3
    if estimates is not None:
        columns = 4
    winds = [wind for scalar, wind in fields]
    high = plot._high_speed(winds, 95)
    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(plot._PANEL_WIDTH * columns, plot._PANEL_HEIGHT * rows),
            squeeze=False,
            layout="constrained",
            subplot_kw={"projection": fields[0][0].points.proj},
        )
        for row in range(rows):
            scalar, wind = fields[row]
            extent = plot._extent([scalar, wind])
            scale, _ = plot._scales([scalar, wind], False)
            times = scalar.points.T.unique().tolist()
            middle = times[len(times) // 2]
            for col, time in enumerate((times[0], times[-1])):
                ax = axes[row, col]
                plot._map(ax, scalar.points.proj, extent)
                plot._draw_time([ax], [scalar], time, None, extent, [scale], high)
            draw_wind(axes[row, 2], wind, middle, extent, high, plot._ARROW_COLOR)
            if estimates is not None:
                draw_wind(axes[row, 3], estimates[row], middle, extent, high, ESTIMATE_COLOR)
            colorbar = fig.colorbar(scale, ax=axes[row, :2], shrink=0.8, extend="both")
            colorbar.set_label(f"{SCALAR_NAMES[settings.VARIABLE]} ({scalar.units})")
            # The case's name, in bold, left of the row's y labels. It goes on two lines,
            # because on one line it is longer than the row is tall and the layout fails.
            label = labels[row].replace(", ", "\n")
            axes[row, 0].text(
                -0.5,
                0.5,
                label,
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                multialignment="center",
                fontweight="semibold",
            )
        # The names of the columns of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time and the scale arrow.
        for ax, name in zip(axes[0, 2:], ("HRRR wind", "Estimate")):
            ax.set_title(name, fontsize=plot._STYLE["font.size"], fontweight="semibold", pad=14)
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        fig.savefig(path)
        plt.close(fig)


def figure_estimate(summaries, fields, estimates, path):
    """Draw Figure 2: one column per case, the RMSE of the estimate and the size of its error.

    `summaries`, `fields` and `estimates` are as in `figure_cases`, and the cases drawn
    are those of Figure 1. The first row is the RMSE of the estimate at every image, with
    a ring on the middle image. The second row is the size of the error at the middle
    image, on one color scale.
    """
    labels = [summaries[position]["tag"] for position in settings.FIGURE_CASES]
    winds = [fields[position][1] for position in settings.FIGURE_CASES]
    columns = len(winds)
    proj = winds[0].points.proj
    times = winds[0].points.T.unique().tolist()
    shown = len(times) // 2
    hours = []
    for time in times:
        hours.append(winds[0].points.time_label(time).replace(" UTC", ""))

    # The size of the error of each case, and its RMSE at each image.
    sizes = []
    curves = []
    for wind, estimate in zip(winds, estimates):
        error = estimate - wind
        size = error.speed()
        curve = []
        for frame in range(len(times)):
            curve.append(size.frames(frame).rms())
        sizes.append(size)
        curves.append(curve)
    # The plots of the RMSE share one axis, and the maps of the error one color scale.
    top = 1.1 * np.max(curves)
    highest = 0.0
    for size in sizes:
        highest = max(highest, np.percentile(size.values.numpy(), 99.5))
    norm = matplotlib.colors.Normalize(0, highest)
    scale = matplotlib.cm.ScalarMappable(norm=norm, cmap=plot._ERROR_CMAP)

    with matplotlib.rc_context(plot._STYLE):
        # The figure is tall enough for the maps to be as wide as their columns, so that
        # the two rows line up.
        fig = plt.figure(
            figsize=(plot._PANEL_WIDTH * columns, plot._PANEL_HEIGHT * 2.2),
            layout="constrained",
        )
        # A short row of plots, and a row of maps.
        grid = fig.add_gridspec(2, columns, height_ratios=(0.5, 1))
        error_axes = []
        for col in range(columns):
            size = sizes[col]
            extent = plot._extent([size])
            middle = times[shown]

            ax = fig.add_subplot(grid[0, col])
            ax.plot(hours, curves[col], color=ERROR_LINE_COLOR, linewidth=1.3, marker=".")
            ax.plot(
                hours[shown],
                curves[col][shown],
                marker="o",
                markersize=7,
                markerfacecolor="none",
                markeredgecolor=ERROR_LINE_COLOR,
            )
            ax.set_ylim(0, top)
            ax.set_xlabel("Time (UTC)")
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            # The case's name, in bold and on two lines as in Figure 1.
            ax.set_title(
                labels[col].replace(", ", "\n"),
                fontsize=plot._STYLE["font.size"],
                fontweight="semibold",
            )
            if col == 0:
                ax.set_ylabel(f"RMSE ({size.units})")
            else:
                ax.tick_params(labelleft=False)

            ax = fig.add_subplot(grid[1, col], projection=proj)
            plot._map(ax, proj, extent)
            plot._draw_scalar(ax, size, middle, scale)
            ax.text(0, plot._TITLE_HEIGHT, size.points.time_label(middle), transform=ax.transAxes)
            if col > 0:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            error_axes.append(ax)
        colorbar = fig.colorbar(scale, ax=error_axes, shrink=0.8, extend="max")
        colorbar.set_label(f"Size of the error ({sizes[0].units})")
        fig.savefig(path)
        plt.close(fig)


def figure_speed_scatter(summaries, speeds, path):
    """Draw the speed of each method's estimate against that of the HRRR wind, by point.

    `speeds` holds what `common_speeds` returns for every case. There is one panel per
    case, in one row. The dots are points of the common set, in space and time, chosen at
    random and the same for every method. Each line is the median of a method over all
    the points of the common set, in bins of the HRRR speed, and a dot on the dashed line
    has equal speeds. The colors and the legend are those of the figure of the RMSE.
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
            n_dots = min(SCATTER_DOTS, len(x))
            chosen = generator.choice(len(x), size=n_dots, replace=False)
            dots_x = []
            dots_y = []
            colors = []
            for key, name in methods:
                dots_x.append(x[chosen])
                dots_y.append(case[key][chosen])
                colors.extend([write.METHOD_COLORS[key]] * n_dots)
            dots_x = np.concatenate(dots_x)
            dots_y = np.concatenate(dots_y)
            colors = np.array(colors)
            # The dots are drawn in a shuffled order, so that no method's dots sit on top.
            order = generator.permutation(len(dots_x))
            ax.scatter(
                dots_x[order],
                dots_y[order],
                c=colors[order],
                s=4,
                linewidths=0,
                alpha=0.6,
                rasterized=True,
            )
            # Both axes end at the largest speed, rounded up to a multiple of 5.
            limit = 5 * math.ceil(max(x.max(), np.nanmax(dots_y)) / 5)
            ax.plot([0, limit], [0, limit], color="#888888", linewidth=0.7, linestyle="--")

            # The median of each method in equal bins of the HRRR speed, over every point.
            edges = np.linspace(x.min(), x.max(), SCATTER_BINS + 1)
            centers = (edges[:-1] + edges[1:]) / 2
            # The bin of each point. The largest speed goes in the last bin.
            bins = np.minimum(np.digitize(x, edges) - 1, SCATTER_BINS - 1)
            for key, name in methods:
                line_x = []
                line_y = []
                for number in range(SCATTER_BINS):
                    inside = bins == number
                    if inside.sum() >= SCATTER_BIN_MINIMUM:
                        line_x.append(centers[number])
                        line_y.append(np.nanmedian(case[key][inside]))
                # A wider white line under each line keeps it clear of the dots.
                ax.plot(line_x, line_y, color="white", linewidth=3)
                ax.plot(
                    line_x,
                    line_y,
                    color=write.METHOD_COLORS[key],
                    linewidth=1.3,
                    label=name,
                )
            ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
            # The same ticks on both axes, at round values.
            ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            # The borders, the grid and the legend are as in the figure of the RMSE.
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.set_title(summary["tag"], fontsize=plot._STYLE["font.size"], fontweight="semibold")
        # One legend, in the corner of the first panel that the dots leave empty.
        axes[0, 0].legend(
            frameon=False,
            loc="upper left",
            fontsize=plot._STYLE["xtick.labelsize"],
        )
        units = summaries[0]["wind_units"]
        fig.supxlabel(f"HRRR wind speed ({units})", fontsize=plot._STYLE["font.size"])
        fig.supylabel(f"Estimated wind speed ({units})", fontsize=plot._STYLE["font.size"])
        fig.savefig(path)
        plt.close(fig)


# ----------------------------------------------------------------------------- run


def run(with_drift):
    """Fit every case, save the results and the figures, and write them into the paper.

    The drift model is fit only if `with_drift`.
    """
    # Checked before any case is fit, so a wrong position does not cost a whole run.
    for position in settings.FIGURE_CASES:
        if not 0 <= position < len(settings.CASES):
            last = len(settings.CASES) - 1
            raise ValueError(f"FIGURE_CASES must hold positions 0 to {last} in CASES.")
    folder = write.RESULTS
    folder.mkdir(parents=True, exist_ok=True)

    summaries = []
    fields = []
    speeds = []
    # The estimates are kept only for the cases of the figures.
    estimates = {}
    for position, case in enumerate(settings.CASES):
        data = load_case(case)
        result = fit_case(data, with_drift)
        summaries.append(summarize(result))
        fields.append((result["scalar"], result["wind"]))
        speeds.append(common_speeds(result))
        if position in settings.FIGURE_CASES:
            estimates[position] = result["estimate"]

    # The settings the paper quotes are saved with the results, so that `write.py` can run
    # later without depending on what settings.py holds by then.
    saved = {
        "settings": {
            "HOURS": settings.HOURS,
            "FACTOR": settings.FACTOR,
            "FIT": settings.FIT,
            "OPTICAL_FLOW": settings.OPTICAL_FLOW,
            "FIGURE_CASES": settings.FIGURE_CASES,
        },
        "cases": summaries,
    }
    with open(folder / "results.json", "w") as file:
        json.dump(saved, file, indent=2)

    write.label_cases(summaries)
    drawn = [estimates[position] for position in settings.FIGURE_CASES]
    figure_cases(summaries, fields, drawn, folder / "cases.pdf")
    figure_estimate(summaries, fields, drawn, folder / "estimate.pdf")
    figure_speed_scatter(summaries, speeds, folder / "speed_scatter.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


def look():
    """Load every case without fitting it, and write its figure and table into the paper."""
    summaries = []
    fields = []
    for case in settings.CASES:
        data = load_case(case)
        summaries.append(describe(data))
        fields.append((data["scalar"], data["wind"]))

    write.label_cases(summaries)
    folder = write.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    figure_cases(summaries, fields, None, folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(write.cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the HRRR cases for the paper.")
    parser.add_argument("--look", action="store_true", help="look at the cases without fitting")
    parser.add_argument("--no-drift", action="store_true", help="leave out the drift model")
    arguments = parser.parse_args()
    if arguments.look:
        look()
    else:
        run(with_drift=not arguments.no_drift)

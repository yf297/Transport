"""Fit the transport model to the HRRR cases, and write the fits into the paper.

    python examples/hrrr/run.py           fit the cases
    python examples/hrrr/run.py --look    look at the cases without fitting them

The cases and every setting are in settings.py. The results go to results/hrrr: the
numbers in results.json, the estimated winds in estimates.pt, and two figures. `write.py`
then writes the numbers, tables and figures of the fit into the paper's HRRR section.

The comparison with optical flow and the drift model is a second step, `compare.py`, which
reads the estimates saved here. After a new fit the paper keeps its last comparison until
`compare.py` has run.

With --look nothing is fit, which takes seconds. It prints the RMS and the maximum of each
case's wind, and writes only the figure of the cases, without its column of the estimate,
and the table of the cases into the paper, so that a day can be judged before it is fit.
The rest of the section keeps the last fit until the next run.
"""

import argparse
import datetime
import json
import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

import settings
import transport
import write
from transport import HOUR, KM, plot

# The estimate is drawn as bright orange arrows, and the HRRR wind as the cyan ones of the
# package. The line of the RMSE is a dark purple.
ESTIMATE_COLOR = "#fb923c"
ERROR_LINE_COLOR = "#3d1785"
RMS_LINE_COLOR = "#8a8a8a"


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20."""
    key = case["date"]
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


# ----------------------------------------------------------------------------- fits


def fit_transport(scalar, wind, time_lengthscale_hours):
    """Fit the transport model to one case, starting from this lengthscale of time.

    An infinite lengthscale of time stays infinite. That is the pure transport model, in
    which the scalar does not change along a trajectory. Return (estimate, model): the
    estimated wind at the points of `wind`, and the fitted values the paper uses.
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
        time_lengthscale=time_lengthscale_hours * HOUR,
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
        "min_time_lengthscale_hours": transport.gp.MIN_TIME_LENGTHSCALE / HOUR,
        "n_blocks": len(flow.blocks),
        "hidden": linear_layers[0].out_features,
        "depth": len(linear_layers) - 1,
        "limit": flow.limit,
    }
    return estimate, model


def load_case(case):
    """Load the scalar and the wind of one case, and print its size and how fast the wind is.

    Return them with the case's name, day and region, as a dictionary.
    """
    name = case_key(case)
    side = case.get("side", settings.SIDE)
    scalar, wind = transport.hrrr.load(
        date=f"{case['date']} {settings.START_HOUR:02d}:00",
        hours=settings.HOURS,
        level=settings.LEVEL,
        center=case["center"],
        side=side,
        factor=settings.FACTOR,
        variable=settings.VARIABLE,
    )
    n_times, n_y, n_x = scalar.points.grid
    n_points = len(scalar.values)
    print(f"{name}: {n_points:,} data points, {n_times} times of {n_x} by {n_y}", flush=True)
    speed = wind.speed()
    rms = speed.rms()
    highest = speed.values.max().item()
    print(f"{name}: wind RMS {rms:.2f}, maximum {highest:.2f} {wind.units}", flush=True)
    return {
        "key": name,
        "date": case["date"],
        "place": case.get("place"),
        "center": list(case["center"]),
        "side_km": side,
        "scalar": scalar,
        "wind": wind,
    }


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
        "date": data["date"],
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


def fit_numbers(wind, estimate, model):
    """Return the RMSE of an estimate of `wind`, and the fitted variances of its model."""
    error = estimate.at(wind.points).values.numpy() - wind.values.numpy()
    return {
        "rmse": _rmse(error),
        "sigma": model["variance"] ** 0.5,
        "noise_variance": model["noise_variance"],
    }


def summarize(data):
    """Return the numbers the paper uses for the fit of one case, as plain Python values."""
    model = data["model"]
    summary = describe(data)
    summary.update(fit_numbers(data["wind"], data["estimate"], model))
    summary["time_lengthscale_hours"] = model["time_lengthscale_hours"]
    summary["model"] = model
    return summary


# ----------------------------------------------------------------------------- figures


def draw_wind(ax, wind, time, extent, high, color):
    """Draw a wind at `time` as arrows of this color, under the time."""
    plot._map(ax, wind.points.proj, extent)
    XY, UV = plot._frame(wind, time)
    rows = plot._arrow_rows(XY, wind.points.grid, extent)
    plot._draw_arrows(ax, XY[rows], UV[rows], extent, high, color)
    ax.text(0, plot._TITLE_HEIGHT, wind.points.time_label(time), transform=ax.transAxes)


def figure_cases(summaries, fields, estimates):
    """Draw Figure 1: one row per case, the scalar at two images, the wind and its estimate.

    `summaries` and `fields` hold every case, the first with its labels and the second as
    (scalar, wind), and the cases drawn are those of FIGURE_CASES. `estimates` holds the
    estimate of each case drawn, in their order. It is None when nothing was fit, and the
    column of the estimate is then left out. The scalar is drawn at the first and last
    image, and the HRRR wind and the estimate at the middle image, the estimate in orange.
    Every panel of arrows has the same scale, which comes from the HRRR winds of all the
    cases drawn. Return the figure.
    """
    labels = [summaries[position]["label"] for position in settings.FIGURE_CASES]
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
            scale, _ = plot._scales([scalar, wind])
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
            name = write.SCALAR_NAMES[settings.VARIABLE].capitalize()
            colorbar.set_label(f"{name} ({scalar.units})")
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
        # points, leaves room for the line with the time.
        for ax, name in zip(axes[0, 2:], ("HRRR wind", "Estimate")):
            ax.set_title(name, fontsize=plot._STYLE["font.size"], fontweight="semibold", pad=14)
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        plt.close(fig)
    return fig


def figure_estimate(labels, winds, estimates):
    """Draw Figure 2: the RMSE of the estimate at every image, one panel per case.

    `labels`, `winds` and `estimates` hold the name, the HRRR wind and the estimate of
    each case drawn. A gray line is the RMS of the HRRR wind at every image. The panels
    share one axis. Return the figure.
    """
    columns = len(winds)
    times = winds[0].points.T.unique().tolist()
    hours = []
    for time in times:
        hours.append(winds[0].points.time_label(time).replace(" UTC", ""))

    # The RMSE of each case at each image, and the RMS of its HRRR wind.
    curves = []
    wind_curves = []
    for wind, estimate in zip(winds, estimates):
        error = estimate - wind
        size = error.speed()
        speed = wind.speed()
        curve = []
        wind_curve = []
        for frame in range(len(times)):
            curve.append(size.frames(frame).rms())
            wind_curve.append(speed.frames(frame).rms())
        curves.append(curve)
        wind_curves.append(wind_curve)
    top = 1.1 * max(np.max(curves), np.max(wind_curves))

    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            1,
            columns,
            figsize=(plot._PANEL_WIDTH * columns, plot._PANEL_HEIGHT),
            squeeze=False,
            layout="constrained",
        )
        for col in range(columns):
            ax = axes[0, col]
            ax.plot(
                hours,
                wind_curves[col],
                color=RMS_LINE_COLOR,
                linewidth=1.3,
                marker=".",
                label="RMS of the HRRR wind",
            )
            ax.plot(
                hours,
                curves[col],
                color=ERROR_LINE_COLOR,
                linewidth=1.3,
                marker=".",
                label="RMSE of the estimate",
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
                ax.set_ylabel(winds[0].units)
                ax.legend(frameon=False, loc="best", fontsize=plot._STYLE["xtick.labelsize"])
            else:
                ax.tick_params(labelleft=False)
        plt.close(fig)
    return fig


# ----------------------------------------------------------------------------- run


def data_settings():
    """Return the settings that decide the data of the cases, with the names of the cases.

    They are saved with a fit, and `compare.py` runs only if they are still the same.
    """
    return {
        "SIDE": settings.SIDE,
        "LEVEL": settings.LEVEL,
        "START_HOUR": settings.START_HOUR,
        "HOURS": settings.HOURS,
        "FACTOR": settings.FACTOR,
        "VARIABLE": settings.VARIABLE,
        "cases": [case_key(case) for case in settings.CASES],
    }


def run():
    """Fit the transport model to every case, save the results and write them into the paper.

    Every case is fit twice: with the settings, and then with the lengthscale of time fixed
    at infinity, the pure transport model. The figures and `compare.py` use the first fit.
    Figure 1 draws the cases of FIGURE_CASES, and Figure 2 draws every case.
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
    estimates = []
    for case in settings.CASES:
        data = load_case(case)
        scalar = data["scalar"]
        wind = data["wind"]
        print(f"{data['key']}: transport model", flush=True)
        # `fit_transport` sets the seed, so a fit depends on no fit before it, and the two
        # fits of a case start from the same flow.
        time_lengthscale_hours = settings.MODEL["time_lengthscale_hours"]
        estimate, model = fit_transport(scalar, wind, time_lengthscale_hours)
        data["estimate"] = estimate
        data["model"] = model
        summary = summarize(data)
        print(f"{data['key']}: pure transport model", flush=True)
        pure_estimate, pure_model = fit_transport(scalar, wind, math.inf)
        summary["pure"] = fit_numbers(wind, pure_estimate, pure_model)
        summaries.append(summary)
        fields.append((data["scalar"], data["wind"]))
        estimates.append(estimate)

    # The settings are saved with the results: those the paper quotes, so that `write.py`
    # can run later whatever settings.py holds by then, and those of the data, so that
    # `compare.py` can tell that it has the cases of this fit. The time names this fit.
    saved_settings = data_settings()
    saved_settings["FIT"] = settings.FIT
    saved_settings["FIGURE_CASES"] = settings.FIGURE_CASES
    saved = {
        "fit_time": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": saved_settings,
        "cases": summaries,
    }
    with open(folder / "results.json", "w") as file:
        json.dump(saved, file, indent=2)
    # The estimated wind of each case at the points of its HRRR wind, for `compare.py`.
    values = {}
    for summary, estimate in zip(summaries, estimates):
        values[summary["key"]] = estimate.values
    torch.save(values, folder / "estimates.pt")

    write.label_cases(summaries)
    drawn = [estimates[position] for position in settings.FIGURE_CASES]
    fig = figure_cases(summaries, fields, drawn)
    fig.savefig(folder / "cases.pdf")
    labels = [summary["label"] for summary in summaries]
    winds = [wind for scalar, wind in fields]
    fig = figure_estimate(labels, winds, estimates)
    fig.savefig(folder / "estimate.pdf")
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
    fig = figure_cases(summaries, fields, None)
    fig.savefig(folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(write.cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the HRRR cases for the paper.")
    parser.add_argument("--look", action="store_true", help="look at the cases without fitting")
    arguments = parser.parse_args()
    if arguments.look:
        look()
    else:
        run()

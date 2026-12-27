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
# package. The line of the RMSE is a dark purple, and that of the pure transport model a
# light purple.
ESTIMATE_COLOR = "#fb923c"
ERROR_LINE_COLOR = "#3d1785"
PURE_LINE_COLOR = "#a78bfa"
RMS_LINE_COLOR = "#8a8a8a"


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20_12utc."""
    key = f"{case['date']}_{case['hour']:02d}utc"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


# ----------------------------------------------------------------------------- fits


def fit_transport(scalar, wind, time_lengthscale_hours):
    """Fit the transport model to one case, starting from this lengthscale of time.

    An infinite lengthscale of time stays infinite. That is the pure transport model, in
    which the scalar does not change along a trajectory. Return (estimate, fitted): the
    estimated wind at the points of `wind`, and the fitted values the paper gives.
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

    fitted = {
        "variance": float(gp.variance),
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "noise_variance": float(gp.noise_variance),
    }
    return estimate, fitted


def load_case(case):
    """Load the scalar and the wind of one case, and print its size and how fast the wind is."""
    name = case_key(case)
    side = case.get("side", settings.SIDE)
    scalar, wind = transport.hrrr.load(
        date=f"{case['date']} {case['hour']:02d}:00",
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
    return scalar, wind


# ----------------------------------------------------------------------------- summary


def rmse(estimate, wind):
    """Return the RMSE of an estimate against `wind` at the estimate's points."""
    error = estimate - wind
    return error.speed().rms()


def describe(case, scalar, wind):
    """Return the numbers the paper uses for the data of one case, which need no fit."""
    points = wind.points
    times = points.T.unique().tolist()
    x = points.XY[:, 0]
    return {
        "key": case_key(case),
        "date": case["date"],
        "place": case.get("place"),
        "center": list(case["center"]),
        "side_km": case.get("side", settings.SIDE),
        "first_time": points.time_label(times[0]).replace(" UTC", ""),
        "last_time": points.time_label(times[-1]).replace(" UTC", ""),
        "n_times": len(times),
        "grid": list(points.grid),
        # Neighboring rows are neighbors along x.
        "spacing_km": abs(x[1] - x[0]).item() / KM,
        "n_points": len(wind.values),
        "scalar_units": scalar.units,
        "rms": wind.speed().rms(),
    }


# ----------------------------------------------------------------------------- figures


def shown(items):
    """Return those of `items`, which hold one entry per case, that Figure 1 draws."""
    return [items[position] for position in settings.FIGURE_CASES]


def figure_cases(labels, scalars, winds, estimates):
    """Draw Figure 1: one row per case, the scalar at two images, the wind and its estimate.

    `labels`, `scalars`, `winds` and `estimates` hold the name, the scalar, the HRRR wind
    and the estimate of each case drawn. `estimates` is None when nothing was fit, and the
    column of the estimate is then left out. The scalar is drawn at the first and last
    image, and the HRRR wind and the estimate at the middle image, the estimate in orange.
    The two have their arrows at the same places, and a key above the first HRRR wind
    gives the length of the arrows. Return the figure.
    """
    rows = len(scalars)
    columns = 3
    if estimates is not None:
        columns = 4
    with matplotlib.rc_context(plot.STYLE):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(plot.PANEL_WIDTH * columns, plot.PANEL_HEIGHT * rows),
            squeeze=False,
            layout="constrained",
            subplot_kw={"projection": scalars[0].points.proj},
        )
        for row in range(rows):
            scalar = scalars[row]
            wind = winds[row]
            extent = plot.map_extent(scalar)
            scale = plot.color_scale(scalar)
            times = scalar.points.T.unique().tolist()
            middle = times[len(times) // 2]
            plot.draw_scalar(axes[row, 0], scalar, times[0], extent, scale)
            plot.draw_scalar(axes[row, 1], scalar, times[-1], extent, scale)
            arrows = plot.draw_velocity(axes[row, 2], wind, middle, extent, plot.ARROW_COLOR)
            if row == 0:
                plot.draw_key(axes[row, 2], arrows, wind.units)
            if estimates is not None:
                plot.draw_velocity(axes[row, 3], estimates[row], middle, extent, ESTIMATE_COLOR)
            colorbar = fig.colorbar(scale, ax=axes[row, :2], shrink=0.8, extend="both")
            name = write.SCALAR_NAMES[settings.VARIABLE].capitalize()
            colorbar.set_label(f"{name} ({scalar.units})")
            # The case's name, in bold, left of the row's y labels.
            axes[row, 0].text(
                -0.5,
                0.5,
                f"Case {labels[row]}",
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="semibold",
            )
        # The names of the columns of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        for ax, name in zip(axes[0, 2:], ("HRRR wind", "Estimate")):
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


def rms_at_images(speed):
    """Return the RMS of a speed at every image, as a list."""
    n_times = len(speed.points.T.unique())
    curve = []
    for frame in range(n_times):
        curve.append(speed.frames(frame).rms())
    return curve


def figure_estimate(labels, winds, estimates, pure_estimates):
    """Draw Figure 2: the RMSE of the estimate at every image, one panel per case.

    `labels`, `winds`, `estimates` and `pure_estimates` hold the name, the HRRR wind, the
    estimate and the estimate of the pure transport model of each case drawn. The RMSE of
    the pure transport model is a dashed line, and `pure_estimates` is None when that model
    was not fit. A gray line is the RMS of the HRRR wind at every image. The panels share
    one axis. Return the figure.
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
        fig, axes = plt.subplots(
            1,
            columns,
            figsize=(plot.PANEL_WIDTH * columns, plot.PANEL_HEIGHT),
            squeeze=False,
            layout="constrained",
        )
        for col in range(columns):
            ax = axes[0, col]
            # The clock times of this case's images.
            points = winds[col].points
            hours = []
            for time in points.T.unique().tolist():
                hours.append(points.time_label(time).replace(" UTC", ""))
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
            # The case's name, in bold as in Figure 1.
            ax.set_title(
                f"Case {labels[col]}",
                fontsize=plot.STYLE["font.size"],
                fontweight="semibold",
            )
            if col == 0:
                ax.set_ylabel(winds[0].units)
                ax.legend(frameon=False, loc="best", fontsize=plot.STYLE["xtick.labelsize"])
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
        "HOURS": settings.HOURS,
        "FACTOR": settings.FACTOR,
        "VARIABLE": settings.VARIABLE,
        "cases": [case_key(case) for case in settings.CASES],
    }


def run():
    """Fit the transport model to every case, save the results and write them into the paper.

    Every case is fit with the settings. If `settings.PURE`, it is fit again with the
    lengthscale of time fixed at infinity, the pure transport model. Figure 1 and
    `compare.py` use the first fit. Figure 1 draws the cases of FIGURE_CASES, and Figure 2
    draws the fits of every case.
    """
    # Checked before any case is fit, so a wrong position does not cost a whole run.
    for position in settings.FIGURE_CASES:
        if not 0 <= position < len(settings.CASES):
            last = len(settings.CASES) - 1
            raise ValueError(f"FIGURE_CASES must hold positions 0 to {last} in CASES.")
    folder = write.RESULTS
    folder.mkdir(parents=True, exist_ok=True)

    summaries = []
    scalars = []
    winds = []
    estimates = []
    pure_estimates = []
    for case in settings.CASES:
        name = case_key(case)
        scalar, wind = load_case(case)
        summary = describe(case, scalar, wind)
        print(f"{name}: transport model", flush=True)
        # `fit_transport` sets the seed, so a fit depends on no fit before it, and the two
        # fits of a case start from the same flow.
        time_lengthscale_hours = settings.MODEL["time_lengthscale_hours"]
        estimate, fitted = fit_transport(scalar, wind, time_lengthscale_hours)
        summary.update(fitted)
        summary["rmse"] = rmse(estimate, wind)
        if settings.PURE:
            print(f"{name}: pure transport model", flush=True)
            pure_estimate, pure = fit_transport(scalar, wind, math.inf)
            pure["rmse"] = rmse(pure_estimate, wind)
            # Its lengthscale of time is infinite, which a JSON file cannot hold.
            del pure["time_lengthscale_hours"]
            summary["pure"] = pure
            pure_estimates.append(pure_estimate)
        summaries.append(summary)
        scalars.append(scalar)
        winds.append(wind)
        estimates.append(estimate)
    if not settings.PURE:
        pure_estimates = None

    # The settings are saved with the results: those the paper quotes, so that `write.py`
    # can run later whatever settings.py holds by then, and those of the data, so that
    # `compare.py` can tell that it has the cases of this fit. The time names this fit.
    saved_settings = data_settings()
    saved_settings["FLOW"] = settings.FLOW
    saved_settings["MODEL"] = settings.MODEL
    saved_settings["FIT"] = settings.FIT
    saved_settings["FIGURE_CASES"] = settings.FIGURE_CASES
    # A bound of the package, which the paper also quotes.
    min_time_lengthscale_hours = transport.model.gp.MIN_TIME_LENGTHSCALE / HOUR
    saved_settings["MIN_TIME_LENGTHSCALE_HOURS"] = min_time_lengthscale_hours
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
    labels = [summary["label"] for summary in summaries]
    fig = figure_cases(shown(labels), shown(scalars), shown(winds), shown(estimates))
    fig.savefig(folder / "cases.pdf")
    fig = figure_estimate(labels, winds, estimates, pure_estimates)
    fig.savefig(folder / "estimate.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


def look():
    """Load every case without fitting it, and write its figure and table into the paper."""
    summaries = []
    scalars = []
    winds = []
    for case in settings.CASES:
        scalar, wind = load_case(case)
        summaries.append(describe(case, scalar, wind))
        scalars.append(scalar)
        winds.append(wind)

    write.label_cases(summaries)
    labels = [summary["label"] for summary in summaries]
    folder = write.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(shown(labels), shown(scalars), shown(winds), None)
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

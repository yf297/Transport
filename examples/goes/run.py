"""Fit the transport model to the GOES cases, and write them into the paper.

    python examples/goes/run.py           fit the cases
    python examples/goes/run.py --look    look at the cases without fitting them

The cases and every setting are in settings.py. Every case is loaded, and its size and
the speed of its DMW vectors are printed. The transport model is then fit to its imagery,
and the RMSE of the estimate against the DMW vectors is printed, in m/s relative to the
ground. The figure of the cases and a command for each number of the text go to
paper/generated/goes. Nothing else is saved.

With --look nothing is fit, which takes seconds, and the figure has no column of the
estimate.
"""

import argparse
import datetime
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

import settings
import transport
from transport import HOUR, KM, plot

# The words for numbers are those of the HRRR example.
sys.path.append(str(Path(__file__).resolve().parents[1] / "hrrr"))
import write as hrrr_write  # noqa: E402

GENERATED = hrrr_write.REPO / "paper" / "generated" / "goes"
HEADER = "% Written by examples/goes/run.py. Do not edit: run the script again.\n"
# The estimate is drawn as bright orange arrows, and DMW as the cyan ones of the package.
ESTIMATE_COLOR = "#fb923c"


def load_case(case):
    """Load the imagery and the DMW vectors of one case, and print its size.

    The imagery keeps every FACTOR-th pixel. Return them with the case's day and region,
    as a dictionary.
    """
    imagery, dmw = transport.goes.load(
        date=f"{case['date']} {settings.START_HOUR:02d}:00",
        hours=settings.HOURS,
        band=settings.BAND,
        center=case["center"],
        side=settings.SIDE,
        every=settings.MINUTES // 5,
    )
    imagery = imagery.grid_subsample(settings.FACTOR)
    name = case["date"]
    n_times, n_y, n_x = imagery.points.grid
    n_points = len(imagery.values)
    print(f"{name}: {n_points:,} data points, {n_times} times of {n_x} by {n_y}", flush=True)
    rms = dmw.speed().rms()
    print(f"{name}: {len(dmw.values):,} DMW vectors, RMS {rms:.2f} {dmw.units}", flush=True)
    return {
        "date": case["date"],
        "place": case["place"],
        "center": list(case["center"]),
        "side_km": settings.SIDE,
        "imagery": imagery,
        "dmw": dmw,
    }


def fit_transport(imagery):
    """Fit the transport model to the imagery of one case, and return its flow.

    The flow gives velocities in the satellite's projection, as the imagery is.
    """
    torch.manual_seed(settings.SEED)
    scaling = transport.Scaling(imagery.points)
    flow = transport.NeuralFlow(scaling, **settings.FLOW)
    gp = transport.TransportGP(
        flow=flow,
        smoothness=settings.MODEL["smoothness"],
        mean=imagery.mean(),
        variance=imagery.variance(),
        lengthscale=settings.MODEL["lengthscale_km"] * KM,
        time_lengthscale=settings.MODEL["time_lengthscale_hours"] * HOUR,
        noise_variance=settings.MODEL["noise_fraction"] * imagery.variance(),
        lengthscale_per_side=settings.MODEL["lengthscale_per_side"],
    )
    transport.fit_scalar(gp, imagery, device=settings.DEVICE, **settings.FIT)
    return flow


def print_error(name, flow, dmw):
    """Print the RMSE of the flow's velocity against the DMW vectors, where they are.

    Both are winds relative to the ground. DMW is itself an estimate from the same images.
    """
    estimate = flow.velocity_sample(dmw.points, device=settings.DEVICE)
    error = transport.goes.ground_velocity(estimate) - dmw
    rmse = error.speed().rms()
    rms = dmw.speed().rms()
    print(f"{name}: RMSE against DMW {rmse:.2f}, DMW RMS {rms:.2f} {dmw.units}", flush=True)


def describe(data):
    """Return the numbers the paper uses for the data of one case."""
    points = data["imagery"].points
    XY = points.XY.numpy() / KM
    times = np.unique(points.T.numpy())
    labels = [points.time_label(time) for time in times]
    return {
        "date": data["date"],
        "place": data["place"],
        "center": data["center"],
        "side_km": data["side_km"],
        "first_time": labels[0].replace(" UTC", ""),
        "last_time": labels[-1].replace(" UTC", ""),
        "n_times": len(times),
        "grid": list(points.grid),
        "spacing_km": float(abs(XY[1, 0] - XY[0, 0])),
    }


def label_cases(summaries):
    """Name each case by its day, since the cases are in one region.

    `label` is its name in the figure, the date. `phrase` follows "the cases" in the text,
    such as "of 18 September 2024".
    """
    for summary in summaries:
        moment = datetime.date.fromisoformat(summary["date"])
        summary["label"] = summary["date"]
        summary["phrase"] = f"of {moment.day} {moment:%B %Y}"


def phrases(cases):
    """Return the cases' phrases joined, with their shared first word said once.

    For example "of 18 September 2024 and 27 December 2024".
    """
    rests = []
    for case in cases:
        first_word, _, rest = case["phrase"].partition(" ")
        rests.append(rest)
    return first_word + " " + hrrr_write.join(rests)


def numbers(summaries):
    """Return the text of numbers.tex: a command for each number of the cases in the prose."""
    first = summaries[0]
    grid = first["grid"]
    shown = [summaries[position] for position in settings.FIGURE_CASES]
    text = HEADER
    text += _command("Cases", hrrr_write.word(len(summaries)))
    text += _command("Band", settings.BAND)
    text += _command("FirstTime", first["first_time"])
    text += _command("LastTime", first["last_time"])
    text += _command("Images", hrrr_write.word(first["n_times"]))
    text += _command("Minutes", settings.MINUTES)
    text += _command("Every", hrrr_write.ORDINALS[settings.FACTOR])
    text += _command("GridX", grid[2])
    text += _command("GridY", grid[1])
    text += _command("Spacing", f"{first['spacing_km']:.0f}")
    text += _command("ShownCases", phrases(shown))
    return text


def _command(name, value):
    r"""Return the line that defines \goes<name> as `value`."""
    return f"\\newcommand{{\\goes{name}}}{{{value}}}\n"


def figure_cases(summaries, fields, estimates):
    """Draw the figure of the cases: one row per case, the imagery, DMW and the estimate.

    `summaries` and `fields` hold every case, the first with its labels and the second as
    (imagery, dmw), and the cases drawn are those of FIGURE_CASES. `estimates` holds the
    estimated velocity of every case on the grid of its imagery. It is None when nothing
    was fit, and the column of the estimate is then left out. The imagery is drawn at the
    first and last image, and the DMW vectors, each where it is, and the estimate at the
    middle image, the estimate in orange. The arrows are velocities in the satellite's
    projection, which is that of the map, and a key above the first panel of DMW gives
    their length. Return the figure.
    """
    labels = [summaries[position]["label"] for position in settings.FIGURE_CASES]
    fields = [fields[position] for position in settings.FIGURE_CASES]
    rows = len(fields)
    winds = [transport.goes.projected_velocity(dmw) for imagery, dmw in fields]
    columns = 3
    if estimates is not None:
        estimates = [estimates[position] for position in settings.FIGURE_CASES]
        columns = 4
    with matplotlib.rc_context(plot.STYLE):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(plot.PANEL_WIDTH * columns, plot.PANEL_HEIGHT * rows),
            squeeze=False,
            layout="constrained",
            subplot_kw={"projection": fields[0][0].points.proj},
        )
        for row in range(rows):
            imagery = fields[row][0]
            extent = plot.map_extent(imagery)
            scale = plot.color_scale(imagery)
            times = imagery.points.T.unique().tolist()
            middle = times[len(times) // 2]
            plot.draw_scalar(axes[row, 0], imagery, times[0], extent, scale)
            plot.draw_scalar(axes[row, 1], imagery, times[-1], extent, scale)
            dmw = winds[row]
            arrows = plot.draw_velocity(axes[row, 2], dmw, middle, extent, plot.ARROW_COLOR)
            if row == 0:
                plot.draw_key(axes[row, 2], arrows, dmw.units)
            if estimates is not None:
                plot.draw_velocity(axes[row, 3], estimates[row], middle, extent, ESTIMATE_COLOR)
            colorbar = fig.colorbar(scale, ax=axes[row, :2], shrink=0.8, extend="both")
            colorbar.set_label(f"Brightness temperature ({imagery.units})")
            # The case's name, in bold, left of the row's y labels.
            axes[row, 0].text(
                -0.5,
                0.5,
                labels[row],
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="semibold",
            )
        # The names of the columns of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        for ax, name in zip(axes[0, 2:], ("DMW", "Estimate")):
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


def run(look):
    """Load every case, fit it unless `look`, and write the figure and the numbers.

    The fit of a case is the transport model on its imagery. Its estimate, on the grid of
    the imagery, is drawn beside the DMW vectors.
    """
    summaries = []
    fields = []
    estimates = []
    for case in settings.CASES:
        data = load_case(case)
        imagery = data["imagery"]
        summaries.append(describe(data))
        fields.append((imagery, data["dmw"]))
        if look:
            continue
        print(f"{case['date']}: transport model", flush=True)
        flow = fit_transport(imagery)
        print_error(case["date"], flow, data["dmw"])
        estimates.append(flow.velocity_sample(imagery.points, device=settings.DEVICE))
    if look:
        estimates = None

    label_cases(summaries)
    GENERATED.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(summaries, fields, estimates)
    fig.savefig(GENERATED / "cases.pdf")
    (GENERATED / "numbers.tex").write_text(numbers(summaries))
    print(f"wrote cases.pdf and numbers.tex in {GENERATED}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the GOES cases for the paper.")
    parser.add_argument("--look", action="store_true", help="look at the cases without fitting")
    arguments = parser.parse_args()
    run(look=arguments.look)

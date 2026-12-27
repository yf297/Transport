"""Draw the GOES cases, and write them into the paper.

    python examples/goes/run.py

The cases and every setting are in settings.py. Nothing is fit yet. Every case is loaded,
its size and the speed of its DMW vectors are printed, and the figure of the cases and a
command for each number of the text go to paper/generated/goes.
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import settings
import transport
from transport import KM, plot

# The words for numbers and the names of the cases are those of the HRRR example.
sys.path.append(str(Path(__file__).resolve().parents[1] / "hrrr"))
import write as hrrr_write  # noqa: E402

GENERATED = hrrr_write.REPO / "paper" / "generated" / "goes"
HEADER = "% Written by examples/goes/run.py. Do not edit: run the script again.\n"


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
    text += _command("ShownCases", hrrr_write.phrases(shown))
    return text


def _command(name, value):
    r"""Return the line that defines \goes<name> as `value`."""
    return f"\\newcommand{{\\goes{name}}}{{{value}}}\n"


def figure_cases(summaries, fields):
    """Draw the figure of the cases: one row per case, the imagery at two images and DMW.

    `summaries` and `fields` hold every case, the first with its labels and the second as
    (imagery, dmw), and the cases drawn are those of FIGURE_CASES. The imagery is drawn at
    the first and last image, and the DMW vectors at the middle image, each where it is.
    Every panel of arrows has the same scale. Return the figure.
    """
    labels = [summaries[position]["label"] for position in settings.FIGURE_CASES]
    fields = [fields[position] for position in settings.FIGURE_CASES]
    rows = len(fields)
    winds = [dmw for imagery, dmw in fields]
    high = plot._high_speed(winds, 95)
    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            rows,
            3,
            figsize=(plot._PANEL_WIDTH * 3, plot._PANEL_HEIGHT * rows),
            squeeze=False,
            layout="constrained",
            subplot_kw={"projection": fields[0][0].points.proj},
        )
        for row in range(rows):
            imagery, dmw = fields[row]
            extent = plot._extent([imagery])
            scale, _ = plot._scales([imagery, dmw])
            times = imagery.points.T.unique().tolist()
            middle = times[len(times) // 2]
            for col, time in enumerate((times[0], times[-1])):
                ax = axes[row, col]
                plot._map(ax, imagery.points.proj, extent)
                plot._draw_time([ax], [imagery], time, None, extent, [scale], high)
            ax = axes[row, 2]
            plot._map(ax, dmw.points.proj, extent)
            XY, UV = plot._frame(dmw, middle)
            plot._draw_arrows(ax, XY, UV, extent, high, plot._ARROW_COLOR)
            ax.text(0, plot._TITLE_HEIGHT, dmw.points.time_label(middle), transform=ax.transAxes)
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
        # The name of the column of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        axes[0, 2].set_title(
            "DMW",
            fontsize=plot._STYLE["font.size"],
            fontweight="semibold",
            pad=14,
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


def run():
    """Load every case, and write its figure and its numbers into the paper."""
    summaries = []
    fields = []
    for case in settings.CASES:
        data = load_case(case)
        summaries.append(describe(data))
        fields.append((data["imagery"], data["dmw"]))

    hrrr_write.label_cases(summaries)
    GENERATED.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(summaries, fields)
    fig.savefig(GENERATED / "cases.pdf")
    (GENERATED / "numbers.tex").write_text(numbers(summaries))
    print(f"wrote cases.pdf and numbers.tex in {GENERATED}", flush=True)


if __name__ == "__main__":
    run()

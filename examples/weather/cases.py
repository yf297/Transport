"""Draw the cases of the weather example and write their table, without fitting anything.

    python examples/weather/cases.py

The cases are those of settings.py. Each is loaded from the data and saved in the data's
folder of results/, where the other scripts read it. The figure of the cases (cases.pdf)
and their table (cases_table.tex) go to the data's folder of paper/generated. The table is
also printed, with the place, the RMS wind and the maximum wind speed of each case, so
that a day can be judged before it is fit. This needs no GPU and no saved fit.
"""

import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import settings
import shared
from transport import plot

# ----------------------------------------------------------------------------- table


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


# ----------------------------------------------------------------------------- figure


def shown(items):
    """Return those of `items`, which hold one entry per case, that the figure draws."""
    return [items[position] for position in settings.FIGURE_CASES]


def figure_cases(labels, scalars, winds):
    """Draw Figure 1: one row per case, the scalar at three images and the data's wind.

    `labels`, `scalars` and `winds` hold the name, the scalar and the wind of each case
    drawn. The scalar is drawn at the first, the middle and the last image, and the wind
    at the middle image. A key above the first wind gives the length of the arrows.
    Return the figure.
    """
    rows = len(scalars)
    columns = 4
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
            wind = winds[row]
            extent = plot.map_extent(scalar)
            scale = plot.color_scale(scalar)
            times = scalar.points.T.unique().tolist()
            middle = times[len(times) // 2]
            plot.draw_scalar(axes[row, 0], scalar, times[0], extent, scale)
            plot.draw_scalar(axes[row, 1], scalar, middle, extent, scale)
            plot.draw_scalar(axes[row, 2], scalar, times[-1], extent, scale)
            arrows = plot.draw_velocity(axes[row, 3], wind, middle, extent, plot.ARROW_COLOR)
            if row == 0:
                plot.draw_key(axes[row, 3], arrows, wind.units)
            colorbar = fig.colorbar(scale, ax=axes[row, :3], shrink=0.8, extend="both")
            name = shared.SCALAR_NAME.capitalize()
            colorbar.set_label(f"{name} ({scalar.units})")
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
        # The name of the column of arrows, in bold above the first row. The gap, in
        # points, leaves room for the line with the time.
        axes[0, 3].set_title(
            f"{shared.DATA_NAME} wind",
            fontsize=plot.STYLE["font.size"],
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


# ----------------------------------------------------------------------------- cases


def cases():
    """Load every case, draw the figure of the cases and write their table."""
    # Checked before any case is loaded, so a wrong position does not cost the loading.
    for position in settings.FIGURE_CASES:
        if not 0 <= position < len(settings.CASES):
            last = len(settings.CASES) - 1
            sys.exit(f"FIGURE_CASES must hold positions 0 to {last} in CASES.")

    labels = shared.case_labels()
    summaries = []
    scalars = []
    winds = []
    samples = {}
    for case in settings.CASES:
        scalar, wind = shared.load_case(case)
        summaries.append(describe(case, wind))
        scalars.append(scalar)
        winds.append(wind)
        samples[shared.case_key(case)] = (scalar, wind)
    # The other scripts read the cases from here, and do not load them again.
    shared.save_cases(samples)

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(shown(labels), shown(scalars), shown(winds))
    fig.savefig(folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)
    print_cases_table(summaries)


if __name__ == "__main__":
    cases()

"""Draw the cases of the HRRR example and write their table, without fitting anything.

    python examples/hrrr/cases.py

The cases are those of settings.py. Each is loaded, and the figure of the cases
(cases.pdf) and their table (cases_table.tex) go to paper/generated/hrrr. The table is
also printed, with the place and the RMS wind of each case, so that a day can be judged
before it is fit. This needs no GPU and no saved fit.
"""

import sys

import matplotlib
import matplotlib.pyplot as plt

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


def describe(label, case, wind):
    """Return what the table of the cases gives for one case, with its letter `label`."""
    points = wind.points
    times = points.T.unique().tolist()
    return {
        "label": label,
        "place": case.get("place"),
        "center": list(case["center"]),
        "date": case["date"],
        "level": case["level"],
        "first_time": points.time_label(times[0]).replace(" UTC", ""),
        "last_time": points.time_label(times[-1]).replace(" UTC", ""),
        "rms": wind.speed().rms(),
    }


def cases_table(summaries):
    """Return the table of the cases: the letter of each, where and when, and its RMS wind."""
    head = ["Case", "Center", "Date", "Time (UTC)", "Level (mb)", "RMS"]
    align = "llllrr"
    rows = []
    for s in summaries:
        cells = [
            s["label"],
            degrees(s["center"]),
            s["date"],
            f"{s['first_time']}--{s['last_time']}",
            f"{s['level']}",
            f"{s['rms']:.1f}",
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return shared.tabular(align, head, "\n".join(rows))


def print_cases_table(summaries):
    """Print the table of the cases as plain text, to read in the terminal.

    It has the numbers of `cases_table`, with the place of each case beside its letter.
    """
    head = ["case", "place", "center", "date", "time (UTC)", "level", "RMS"]
    rows = [head]
    for s in summaries:
        center = s["center"]
        cells = [
            s["label"],
            str(s["place"]),
            f"({center[0]:g}, {center[1]:g})",
            s["date"],
            f"{s['first_time']}-{s['last_time']}",
            f"{s['level']}",
            f"{s['rms']:.2f}",
        ]
        rows.append(cells)
    shared.print_rows(rows)


# ----------------------------------------------------------------------------- figure


def shown(items):
    """Return those of `items`, which hold one entry per case, that the figure draws."""
    return [items[position] for position in settings.FIGURE_CASES]


def figure_cases(labels, scalars, winds):
    """Draw Figure 1: one row per case, the scalar at three images with the wind over it.

    `labels`, `scalars` and `winds` hold the name, the scalar and the HRRR wind of each
    case drawn. The three images are the first, the middle and the last, and the arrows
    of the wind are at the same places in each. A key above the last panel of the first
    row gives the length of the arrows. Return the figure.
    """
    rows = len(scalars)
    columns = 3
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
            scale = plot.band_scale(scalar)
            times = scalar.points.T.unique().tolist()
            shown_times = [times[0], times[len(times) // 2], times[-1]]
            for col in range(columns):
                time = shown_times[col]
                plot.draw_scalar_bands(axes[row, col], scalar, time, extent, scale)
                arrows = plot.draw_velocity_over(axes[row, col], wind, time, plot.OVER_COLOR)
            if row == 0:
                plot.draw_key(axes[row, columns - 1], arrows, wind.units)
            colorbar = fig.colorbar(scale, ax=axes[row, :], shrink=0.8, extend="both")
            name = shared.SCALAR_NAMES[settings.VARIABLE].capitalize()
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
    for label, case in zip(labels, settings.CASES):
        scalar, wind = shared.load_case(case)
        summaries.append(describe(label, case, wind))
        scalars.append(scalar)
        winds.append(wind)

    folder = shared.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    fig = figure_cases(shown(labels), shown(scalars), shown(winds))
    fig.savefig(folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)
    print_cases_table(summaries)


if __name__ == "__main__":
    cases()

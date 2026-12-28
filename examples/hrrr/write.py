r"""Write the numbers, tables and figures of the paper's HRRR section from saved results.

    python examples/hrrr/write.py

`run.py` and `compare.py` call this when they end. Run it alone to write the paper again
from the results saved in results/hrrr, without fitting again.

The prose of the section is written by hand in paper/sections/hrrr.tex. This writes only
what changes with a run, into paper/generated/hrrr. From the fit of `run.py`:

    numbers.tex              a command for each number in the prose, such as \hrrrCases
    cases_table.tex          the table of the cases and the table of the fits
    fit_table.tex
    cases.pdf                the figure of the cases and the figure of the estimate
    estimate.pdf

and from the comparison of `compare.py`:

    comparison_numbers.tex   the commands of the comparison, such as \hrrrBestAmong
    comparison.pdf           the figure of the comparison

The comparison is written only if it was made from the saved fit. After a new fit, its
files in the paper stay as they were until `compare.py` has run.

The table of the fits is also printed as plain text, to read in the terminal, and
`run.py --look` prints the table of the cases the same way.
"""

import json
import math
import shutil
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "hrrr"
GENERATED = REPO / "paper" / "generated" / "hrrr"

# The name of each scalar in the text: in short, and in full where the text introduces it.
SCALAR_NAMES = {"water_vapor": "water vapor", "dewpoint": "dew point"}
SCALAR_FULL_NAMES = {
    "water_vapor": "water vapor (specific humidity)",
    "dewpoint": "dew point temperature",
}
NUMBER_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
ORDINALS = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
]
# The commands of the drift model's numbers.
DRIFT_COMMANDS = [
    "Windows",
    "Bandwidths",
    "Stride",
    "StridePoints",
    "CommonDrift",
]
# The names of the cases, in their order.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEADER = "% Written by examples/hrrr/write.py. Do not edit: run the script again.\n"


# ----------------------------------------------------------------------------- words


def word(n):
    """Return a small count as a word, such as "six"."""
    if 0 <= n < len(NUMBER_WORDS):
        return NUMBER_WORDS[n]
    return str(n)


def join(items):
    """Return the items as "a, b and c"."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def span(values, digits):
    """Return "low--high" over the values, or one value when they print the same."""
    low = f"{min(values):.{digits}f}"
    high = f"{max(values):.{digits}f}"
    if low == high:
        return low
    return f"{low}--{high}"


def among(k, n):
    """Return where something holds: "in every case", "in two of the four cases"."""
    if k == n and n == 2:
        return "in both cases"
    if k == n:
        return "in every case"
    if k == 0:
        return "in none of the cases"
    return f"in {word(k)} of the {word(n)} cases"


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


def fraction(value):
    """Return a Matérn smoothness as a fraction, such as 3/2."""
    fractions = {0.5: "1/2", 1.5: "3/2", 2.5: "5/2"}
    if value in fractions:
        return fractions[value]
    return f"{value:g}"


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


# ----------------------------------------------------------------------------- names


def label_cases(summaries):
    """Give each case its letter, in the order of the cases: A, B, C and so on.

    The letter is the case's `label`: its name in the tables, the text and the figures.
    The table of the cases gives the date of each letter.
    """
    for i, s in enumerate(summaries):
        s["label"] = LETTERS[i]


# ----------------------------------------------------------------------------- numbers


def _command(name, value):
    r"""Return the line that defines \hrrr<name> as `value`."""
    return f"\\newcommand{{\\hrrr{name}}}{{{value}}}\n"


def numbers(summaries, settings):
    """Return the text of numbers.tex: a command for each number of the fit in the prose."""
    n = len(summaries)
    first = summaries[0]
    n_images = first["n_times"]
    grid = first["grid"]
    shown = [summaries[i] for i in settings["FIGURE_CASES"]]

    text = HEADER

    text += "\n% The cases.\n"
    text += _command("Cases", word(n))
    text += _command("Side", span([s["side_km"] for s in summaries], 0))
    # The center of the first case, which the prose gives when the cases share a region.
    text += _command("Center", degrees(first["center"]))
    text += _command("Level", span([s["level"] for s in summaries], 0))
    text += _command("Scalar", SCALAR_NAMES[settings["VARIABLE"]])
    text += _command("ScalarFull", SCALAR_FULL_NAMES[settings["VARIABLE"]])
    text += _command("ScalarUnits", first["scalar_units"])
    # The times of the first case, which the prose gives when the cases share their hours.
    text += _command("FirstTime", first["first_time"])
    text += _command("LastTime", first["last_time"])
    text += _command("Images", word(n_images))
    text += _command("ImageCount", n_images)
    text += _command("LastImage", n_images - 1)
    text += _command("Hours", word(settings["HOURS"]))
    text += _command("Every", ORDINALS[settings["FACTOR"]])
    text += _command("GridX", grid[2])
    text += _command("GridY", grid[1])
    text += _command("Locations", f"{grid[1] * grid[2]:,}")
    text += _command("Spacing", f"{first['spacing_km']:g}")
    text += _command("Points", f"{first['n_points']:,}")
    rms = [s["rms"] for s in summaries]
    text += _command("RmsMin", f"{min(rms):.1f}")
    text += _command("RmsMax", f"{max(rms):.1f}")
    # The letters of the cases of Figure 1, which follow "the cases" in the prose.
    text += _command("ShownCases", join([s["label"] for s in shown]))

    text += "\n% The settings of the transport model.\n"
    flow = settings["FLOW"]
    model = settings["MODEL"]
    fit = settings["FIT"]
    text += _command("Blocks", flow["n_blocks"])
    text += _command("Depth", flow["depth"])
    text += _command("Width", flow["hidden"])
    text += _command("Lipschitz", f"{flow['limit']:g}")
    text += _command("Smoothness", fraction(model["smoothness"]))
    text += _command("Centers", model["lengthscale_per_side"])
    text += _command("MinTimeLengthscale", f"{settings['MIN_TIME_LENGTHSCALE_HOURS']:g}")
    text += _command("Steps", f"{fit['max_steps']:,}")

    text += "\n% The fits of the transport model.\n"
    text += _command("Rmse", span([s["rmse"] for s in summaries], 1))
    # Without the fits of the pure transport model, the paper shows ?? for their RMSE.
    pure_rmse = "??"
    if "pure" in first:
        pure_rmse = span([s["pure"]["rmse"] for s in summaries], 1)
    text += _command("PureRmse", pure_rmse)
    text += _command(
        "TimeLengthscale",
        span([s["time_lengthscale_hours"] for s in summaries], 1),
    )
    return text


def lowest_rmse(summary, name):
    """Return the lowest RMSE in one case of the methods called `name`, over their settings.

    The windows of the drift model are all called "Drift", so theirs is the lowest of any
    window and any bandwidth.
    """
    lowest = math.inf
    for method in summary["methods"]:
        if method["name"] == name:
            lowest = min(lowest, min(method["rmse"]))
    return lowest


def comparison_numbers(summaries, settings):
    """Return the text of comparison_numbers.tex: a command for each number of the comparison.

    `summaries` holds the comparison of every case, and `settings` those of the
    comparison. The RMSE given for TV-L1 and for the drift model is the lowest over their
    settings in each case, which favors them.
    """
    n = len(summaries)
    first = summaries[0]

    text = HEADER

    text += "\n% The comparison with the drift model and optical flow.\n"
    common_grid = first["common_grid"]
    text += _command("MiddleImages", word(common_grid[0]))
    text += _command("CommonGridX", common_grid[2])
    text += _command("CommonGridY", common_grid[1])
    text += _command("CommonPoints", f"{first['n_common']:,}")
    # The cases in which the transport model is below every setting of every other method.
    best = 0
    for s in summaries:
        others = min(lowest_rmse(s, "TV-L1"), lowest_rmse(s, "Drift"))
        if lowest_rmse(s, "Transport") < others:
            best += 1
    text += _command("BestAmong", among(best, n))
    text += _command(
        "CommonTransport",
        span([lowest_rmse(s, "Transport") for s in summaries], 2),
    )
    text += _command(
        "CommonOpticalFlow",
        span([lowest_rmse(s, "TV-L1") for s in summaries], 2),
    )
    attachments = [f"{value:g}" for value in settings["OPTICAL_FLOW"]["attachments"]]
    text += _command("Attachments", ", ".join(attachments))

    text += "\n% The drift model. In a run without it, each of its numbers is a dash.\n"
    if "drift_info" not in first:
        for name in DRIFT_COMMANDS:
            text += _command(name, "--")
        return text
    drift = first["drift_info"]
    stride = drift["center_step"] * drift["spacing_km"]
    # The windows, each a method of its own, and the bandwidths each was smoothed with.
    windows = []
    for method in first["methods"]:
        if method["name"] == "Drift":
            windows.append(f"{method['window_km']:g}")
            bandwidths = [f"{value:g}" for value in method["settings"]]
    text += _command("Windows", ", ".join(windows))
    text += _command("Bandwidths", ", ".join(bandwidths))
    text += _command("Stride", f"{stride:g}")
    text += _command("StridePoints", word(drift["center_step"]))
    text += _command("CommonDrift", span([lowest_rmse(s, "Drift") for s in summaries], 2))
    return text


# ----------------------------------------------------------------------------- tables


def _tabular(align, head, rows):
    """Return a tabular with booktabs rules."""
    text = HEADER
    text += f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}\n"
    text += "\\toprule\n"
    text += " & ".join(head) + " \\\\\n"
    text += "\\midrule\n"
    text += rows + "\n"
    text += "\\bottomrule\n"
    text += "\\end{tabular}\n"
    return text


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
    return _tabular(align, head, "\n".join(rows))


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
    return _tabular(align, head, "\n".join(rows))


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
    _print_rows(rows)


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
    _print_rows(rows)


def _print_rows(rows):
    """Print rows of cells as a table, every column as wide as its longest cell."""
    widths = []
    for column in range(len(rows[0])):
        widths.append(max(len(row[column]) for row in rows))
    for row in rows:
        cells = []
        for cell, width in zip(row, widths):
            cells.append(cell.ljust(width))
        print("  ".join(cells).rstrip(), flush=True)


# ----------------------------------------------------------------------------- write


def write_paper():
    """Write the generated files of the paper from the saved results.

    The files of the fit are always written. Those of the comparison are written only if
    the saved comparison was made from the saved fit.
    """
    folder = RESULTS
    with open(folder / "results.json") as file:
        fit = json.load(file)
    summaries = fit["cases"]
    label_cases(summaries)

    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "numbers.tex").write_text(numbers(summaries, fit["settings"]))
    (GENERATED / "cases_table.tex").write_text(cases_table(summaries))
    (GENERATED / "fit_table.tex").write_text(fit_table(summaries))
    shutil.copyfile(folder / "cases.pdf", GENERATED / "cases.pdf")
    shutil.copyfile(folder / "estimate.pdf", GENERATED / "estimate.pdf")
    print(f"wrote the fit in {GENERATED} from {folder}")
    print_fit_table(summaries)

    made_from = None
    if (folder / "comparison.json").exists():
        with open(folder / "comparison.json") as file:
            comparison = json.load(file)
        made_from = comparison["fit_time"]
    if made_from != fit["fit_time"]:
        print("The comparison in the paper is not of this fit: run compare.py to update it.")
        return
    text = comparison_numbers(comparison["cases"], comparison["settings"])
    (GENERATED / "comparison_numbers.tex").write_text(text)
    shutil.copyfile(folder / "comparison.pdf", GENERATED / "comparison.pdf")
    print(f"wrote the comparison in {GENERATED} from {folder}")


if __name__ == "__main__":
    write_paper()

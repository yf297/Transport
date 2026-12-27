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
    compare_table.tex        the table of the comparison

The comparison is written only if it was made from the saved fit. After a new fit, its
files in the paper stay as they were until `compare.py` has run.

The table of the fits is also printed as plain text, to read in the terminal.
"""

import datetime
import json
import math
import shutil
from collections import Counter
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
METHODS = (("of", "TV-L1"), ("drift", "Drift"), ("tr", "Transport"))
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
    """Name each case for the tables, the text and the figures.

    `label` is its first cell in a table and its name in a figure: the place when the cases
    are in different regions (its coordinates when it has no place), else its date.
    `phrase` follows "the case" in the text: "over Michigan", or "of 18 September 2024" in
    one region. Places that more than one case has also get the date.
    """
    several_regions = not _one_region(summaries)
    for s in summaries:
        moment = datetime.date.fromisoformat(s["date"])
        s["day"] = f"{moment.day} {moment:%B %Y}"
        if not several_regions:
            s["label"] = s["date"]
            s["phrase"] = f"of {s['day']}"
        elif s["place"]:
            s["label"] = s["place"]
            s["phrase"] = f"over {s['place']}"
        else:
            s["label"] = degrees(s["center"])
            s["phrase"] = f"centered at {degrees(s['center'])}"
    counts = Counter(s["label"] for s in summaries)
    for s in summaries:
        if several_regions and counts[s["label"]] > 1:
            s["label"] += f", {s['date']}"
            s["phrase"] += f" on {s['day']}"


def phrases(cases):
    """Return the cases' phrases joined, with a shared first word said once.

    For example "over Michigan and South Carolina" or "of 18 September and 27 December 2024".
    """
    first_words = []
    rests = []
    for case in cases:
        first_word, _, rest = case["phrase"].partition(" ")
        first_words.append(first_word)
        rests.append(rest)
    if len(cases) > 1 and len(set(first_words)) == 1:
        return first_words[0] + " " + join(rests)
    return join([case["phrase"] for case in cases])


def _one_region(summaries):
    """Return whether every case has the same center and side."""
    regions = {(tuple(s["center"]), s["side_km"]) for s in summaries}
    return len(regions) == 1


def _first_cell(summaries, i):
    """Return the label of case `i` for a table, or nothing when the row above has the same."""
    if i > 0 and summaries[i - 1]["label"] == summaries[i]["label"]:
        return ""
    return summaries[i]["label"]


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
    text += _command("Level", settings["LEVEL"])
    text += _command("Scalar", SCALAR_NAMES[settings["VARIABLE"]])
    text += _command("ScalarFull", SCALAR_FULL_NAMES[settings["VARIABLE"]])
    text += _command("ScalarUnits", first["scalar_units"])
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
    text += _command("ShownCases", phrases(shown))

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
    text += _command("PureRmse", span([s["pure"]["rmse"] for s in summaries], 1))
    text += _command(
        "TimeLengthscale",
        span([s["time_lengthscale_hours"] for s in summaries], 1),
    )
    return text


def comparison_numbers(summaries, settings):
    """Return the text of comparison_numbers.tex: a command for each number of the comparison.

    `summaries` holds the fit and the comparison of every case, and `settings` those of
    the comparison.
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
    best = 0
    for s in summaries:
        if min(s["common_rmse"], key=s["common_rmse"].get) == "tr":
            best += 1
    text += _command("BestAmong", among(best, n))
    text += _command("CommonTransport", span([s["common_rmse"]["tr"] for s in summaries], 2))
    text += _command(
        "CommonOpticalFlow",
        span([s["common_rmse"]["of"] for s in summaries], 2),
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
    # The windows and the bandwidths that were tried, in km.
    windows = [f"{value:g}" for value in drift["windows_km"]]
    bandwidths = [f"{value:g}" for value in drift["bandwidths_km"]]
    text += _command("Windows", ", ".join(windows))
    text += _command("Bandwidths", ", ".join(bandwidths))
    text += _command("Stride", f"{stride:g}")
    text += _command("StridePoints", word(drift["center_step"]))
    text += _command("CommonDrift", span([s["common_rmse"]["drift"] for s in summaries], 2))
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
    """Return the table of the cases: where and when, and the RMS wind speed.

    It has a case and a center column when the cases differ in region, and a side column
    when they differ in side.
    """
    one_region = _one_region(summaries)
    one_side = len({s["side_km"] for s in summaries}) == 1
    head = []
    align = ""
    if not one_region:
        head += ["Case", "Center"]
        align += "ll"
    if not one_region and not one_side:
        head.append("Side (km)")
        align += "r"
    head += ["Date", "RMS"]
    align += "lr"

    rows = []
    for i, s in enumerate(summaries):
        cells = []
        if not one_region:
            cells += [s["label"], degrees(s["center"])]
        if not one_region and not one_side:
            cells.append(f"{s['side_km']:g}")
        if one_region:
            cells.append(_first_cell(summaries, i))
        else:
            cells.append(s["date"])
        cells.append(f"{s['rms']:.1f}")
        rows.append(" & ".join(cells) + " \\\\")
    return _tabular(align, head, "\n".join(rows))


def _first_column(summaries):
    """Return the head of the column that names a case in a results table."""
    if _one_region(summaries):
        return "Date"
    return "Case"


def _bold(text):
    """Return the text in bold."""
    return f"\\textbf{{{text}}}"


def fit_table(summaries):
    """Return the table of fitted parameters, RMS wind and RMSE, two rows per case.

    The second row of a case is its fit with the lengthscale of time fixed at infinity.
    The lower RMSE of the two is in bold, and a line divides the cases.
    """
    head = [
        _first_column(summaries),
        "$\\hat\\sigma^2$",
        "$\\hat l_0$",
        "$\\hat\\tau^2$",
        "RMS",
        "RMSE",
    ]
    align = "lccccc"

    rows = []
    for i, s in enumerate(summaries):
        pure = s["pure"]
        rmse = f"{s['rmse']:.2f}"
        pure_rmse = f"{pure['rmse']:.2f}"
        if s["rmse"] < pure["rmse"]:
            rmse = _bold(rmse)
        else:
            pure_rmse = _bold(pure_rmse)
        if i > 0:
            rows.append("\\midrule")
        cells = [
            _first_cell(summaries, i),
            physical(s["variance"]),
            f"{s['time_lengthscale_hours']:.1f}",
            power_of_ten(s["noise_variance"]),
            f"{s['rms']:.2f}",
            rmse,
        ]
        rows.append(" & ".join(cells) + " \\\\")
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
    star marks the lower RMSE of a case, where the paper's table has it in bold.
    """
    head = [
        _first_column(summaries).lower(),
        "fit",
        "variance",
        "l0 (h)",
        "noise",
        "RMS",
        "RMSE",
    ]
    rows = [head]
    for i, s in enumerate(summaries):
        pure = s["pure"]
        star = ""
        pure_star = " *"
        if s["rmse"] < pure["rmse"]:
            star = " *"
            pure_star = ""
        cells = [
            _first_cell(summaries, i),
            "full",
            significant(s["variance"], 3),
            f"{s['time_lengthscale_hours']:.1f}",
            significant(s["noise_variance"], 3),
            f"{s['rms']:.2f}",
            f"{s['rmse']:.2f}{star}",
        ]
        rows.append(cells)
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

    # Every column is as wide as its longest cell.
    widths = []
    for column in range(len(head)):
        widths.append(max(len(row[column]) for row in rows))
    for row in rows:
        cells = []
        for cell, width in zip(row, widths):
            cells.append(cell.ljust(width))
        print("  ".join(cells).rstrip(), flush=True)


def _methods(summaries):
    """Return the (key, label) of the methods that were run, in the order of METHODS."""
    methods = []
    for method in METHODS:
        if method[0] in summaries[0]["common_rmse"]:
            methods.append(method)
    return methods


def compare_table(summaries):
    """Return the table of RMS wind and RMSE on the common set, the lowest RMSE in bold.

    Beside the RMSE of TV-L1 and of the drift model, a narrow column in smaller type holds
    in parentheses what was kept for each case: the attachment of TV-L1, and the window
    and the bandwidth of the drift model in km.
    """
    methods = _methods(summaries)
    # A column of settings: close to the RMSE on its left, and in smaller type.
    setting = "@{\\hspace{0.4em}}>{\\scriptsize}l"
    head = [_first_column(summaries), "RMS"]
    align = "lc"
    for key, label in methods:
        head.append(label)
        align += "c"
        if key == "of":
            head.append("($\\lambda$)")
            align += setting
        if key == "drift":
            head.append("($w$, $b$)")
            align += setting

    rows = []
    for i, s in enumerate(summaries):
        best = min(s["common_rmse"], key=s["common_rmse"].get)
        cells = [_first_cell(summaries, i), f"{s['rms_common']:.2f}"]
        for key, _ in methods:
            value = f"{s['common_rmse'][key]:.2f}"
            if key == best:
                value = _bold(value)
            cells.append(value)
            if key == "of":
                cells.append(f"({s['attachment']:g})")
            if key == "drift":
                drift = s["drift_info"]
                cells.append(f"({drift['window_km']:g}, {drift['bandwidth_km']:g})")
        rows.append(" & ".join(cells) + " \\\\")
    return _tabular(align, head, "\n".join(rows))


# ----------------------------------------------------------------------------- write


def merged(fits, comparisons):
    """Return the summary of every case with the numbers of its comparison added."""
    summaries = []
    for fit, comparison in zip(fits, comparisons):
        summary = dict(fit)
        summary.update(comparison)
        summaries.append(summary)
    return summaries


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
    summaries = merged(fit["cases"], comparison["cases"])
    label_cases(summaries)
    text = comparison_numbers(summaries, comparison["settings"])
    (GENERATED / "comparison_numbers.tex").write_text(text)
    (GENERATED / "compare_table.tex").write_text(compare_table(summaries))
    print(f"wrote the comparison in {GENERATED} from {folder}")


if __name__ == "__main__":
    write_paper()

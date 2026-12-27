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
    speed_scatter.pdf        its two figures
    rmse_against_rms.pdf

The comparison is written only if it was made from the saved fit. After a new fit, its
files in the paper stay as they were until `compare.py` has run.
"""

import datetime
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "hrrr"
GENERATED = REPO / "paper" / "generated" / "hrrr"

METHODS = (("of", "TV-L1"), ("drift", "Drift"), ("tr", "Transport"))
METHOD_COLORS = {"of": "#00b894", "drift": "#f47230", "tr": "#257de0"}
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
    "WindowPoints",
    "WindowWidth",
    "Stride",
    "Bandwidth",
    "CommonDrift",
    "DriftSlowest",
    "DriftFastest",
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


def _name(summary, several_levels):
    """Return what must differ between two cases for their labels to tell them apart."""
    if several_levels:
        return (summary["label"], summary["level"])
    return (summary["label"], None)


def _tell_apart(summaries, several_levels, by):
    """Add the date or the first time to the labels that more than one case has."""
    names = [_name(s, several_levels) for s in summaries]
    counts = Counter(names)
    for s, name in zip(summaries, names):
        if counts[name] == 1:
            continue
        if by == "date":
            extra_label = f", {s['date']}"
            extra_phrase = f" on {s['day']}"
        else:
            extra_label = f" ({s['first_time']} UTC)"
            extra_phrase = f" ({s['first_time']} UTC)"
        if extra_label not in s["label"]:
            s["label"] += extra_label
            s["phrase"] += extra_phrase


def label_cases(summaries):
    """Name each case for the tables, the text and the figures.

    `label` is its first cell in a table: the place when the cases are in different regions
    (its coordinates when it has no place), else its date. `phrase` follows "the case" in
    the text: "over Michigan", or "of 18 September 2024" in one region, with the level when
    the levels differ. `tag` names it in a figure: the label with the level. Cases that
    would get the same name also get their date or first time.
    """
    several_levels = len({s["level"] for s in summaries}) > 1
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
    _tell_apart(summaries, several_levels, "date")
    _tell_apart(summaries, several_levels, "time")
    for s in summaries:
        s["tag"] = f"{s['label']}, {s['level']} mb"
        if several_levels:
            s["phrase"] += f" at {s['level']}mb"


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


def _one_level(summaries):
    """Return whether every case is at the same pressure level."""
    levels = {s["level"] for s in summaries}
    return len(levels) == 1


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
    model = first["model"]
    fit = settings["FIT"]
    text += _command("Blocks", model["n_blocks"])
    text += _command("Depth", model["depth"])
    text += _command("Width", model["hidden"])
    text += _command("Lipschitz", f"{model['limit']:g}")
    text += _command("Smoothness", fraction(model["smoothness"]))
    text += _command("Centers", model["lengthscale_per_side"])
    text += _command("MinTimeLengthscale", f"{model['min_time_lengthscale_hours']:g}")
    text += _command("Steps", f"{fit['max_steps']:,}")
    text += _command("Batch", f"{fit['batch_size']:,}")
    text += _command("BatchLocations", f"{fit['batch_size'] // n_images:,}")

    text += "\n% The fits of the transport model.\n"
    text += _command("Rmse", span([s["rmse"] for s in summaries], 1))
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
    # The slowest and the fastest case, by the RMS of the HRRR wind on the common set.
    by_speed = sorted(summaries, key=_rms_common)
    slowest = by_speed[0]
    fastest = by_speed[-1]
    text += _command("SlowestCase", slowest["phrase"])
    text += _command("FastestCase", fastest["phrase"])
    text += _command("TransportSlowest", f"{slowest['common_rmse']['tr']:.2f}")
    text += _command("TransportFastest", f"{fastest['common_rmse']['tr']:.2f}")

    text += "\n% The drift model. In a run without it, each of its numbers is a dash.\n"
    if "drift_info" not in first:
        for name in DRIFT_COMMANDS:
            text += _command(name, "--")
        return text
    drift = first["drift_info"]
    stride = drift["center_step"] * drift["spacing_km"]
    bandwidths = [s["drift_info"]["bandwidth_km"] for s in summaries]
    text += _command("WindowPoints", 2 * drift["half_width"] + 1)
    text += _command("WindowWidth", f"{2 * drift['half_width'] * drift['spacing_km']:g}")
    text += _command("Stride", f"{stride:g}")
    text += _command("Bandwidth", span(bandwidths, 0))
    text += _command("CommonDrift", span([s["common_rmse"]["drift"] for s in summaries], 2))
    text += _command("DriftSlowest", f"{slowest['common_rmse']['drift']:.2f}")
    text += _command("DriftFastest", f"{fastest['common_rmse']['drift']:.2f}")
    return text


def _rms_common(summary):
    """Return the RMS of the HRRR wind on the common set, to sort the cases by."""
    return summary["rms_common"]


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

    It has a case and a center column when the cases differ in region, a side column when
    they differ in side, and a level column when they differ in level.
    """
    one_region = _one_region(summaries)
    one_side = len({s["side_km"] for s in summaries}) == 1
    one_level = _one_level(summaries)
    head = []
    align = ""
    if not one_region:
        head += ["Case", "Center"]
        align += "ll"
    if not one_region and not one_side:
        head.append("Side (km)")
        align += "r"
    head += ["Date", "UTC"]
    align += "lc"
    if not one_level:
        head.append("Level (mb)")
        align += "c"
    head.append("RMS")
    align += "r"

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
        cells.append(f"{s['first_time']}--{s['last_time']}")
        if not one_level:
            cells.append(f"{s['level']}")
        cells.append(f"{s['rms']:.1f}")
        rows.append(" & ".join(cells) + " \\\\")
    return _tabular(align, head, "\n".join(rows))


def _first_columns(summaries):
    """Return the head and alignment of the columns that name a case in a results table."""
    head = ["Date"]
    align = "l"
    if not _one_region(summaries):
        head = ["Case"]
    if not _one_level(summaries):
        head.append("Level (mb)")
        align += "c"
    return head, align


def _bold(text):
    """Return the text in bold."""
    return f"\\textbf{{{text}}}"


def fit_table(summaries):
    """Return the table of fitted parameters, RMS wind and RMSE, one row per case."""
    one_level = _one_level(summaries)
    head, align = _first_columns(summaries)
    head += [
        "$\\hat\\sigma^2$",
        "$\\hat l_0$",
        "$\\hat\\tau^2$",
        "RMS",
        "RMSE",
    ]
    align += "ccccc"

    rows = []
    for i, s in enumerate(summaries):
        cells = [_first_cell(summaries, i)]
        if not one_level:
            cells.append(f"{s['level']}")
        cells += [
            physical(s["sigma"] ** 2),
            f"{s['time_lengthscale_hours']:.1f}",
            power_of_ten(s["noise_variance"]),
            f"{s['rms']:.2f}",
            f"{s['rmse']:.2f}",
        ]
        rows.append(" & ".join(cells) + " \\\\")
    return _tabular(align, head, "\n".join(rows))


def _methods(summaries):
    """Return the (key, label) of the methods that were run, in the order of METHODS."""
    methods = []
    for method in METHODS:
        if method[0] in summaries[0]["common_rmse"]:
            methods.append(method)
    return methods


def compare_table(summaries):
    """Return the table of RMS wind and RMSE on the common set, the lowest RMSE in bold.

    The last column is the attachment that was kept for TV-L1.
    """
    one_level = _one_level(summaries)
    methods = _methods(summaries)
    head, align = _first_columns(summaries)
    head.append("RMS")
    align += "c"
    for _, label in methods:
        head.append(label)
        align += "c"
    head.append("$\\lambda$")
    align += "c"

    rows = []
    for i, s in enumerate(summaries):
        best = min(s["common_rmse"], key=s["common_rmse"].get)
        cells = [_first_cell(summaries, i)]
        if not one_level:
            cells.append(f"{s['level']}")
        cells.append(f"{s['rms_common']:.2f}")
        for key, _ in methods:
            value = f"{s['common_rmse'][key]:.2f}"
            if key == best:
                value = _bold(value)
            cells.append(value)
        cells.append(f"{s['attachment']:g}")
        rows.append(" & ".join(cells) + " \\\\")
    return _tabular(align, head, "\n".join(rows))


# ----------------------------------------------------------------------------- figure


def figure_rmse_against_rms(summaries, path):
    """Draw the RMSE on the common set against the RMS wind there, one line per method.

    Each point is a case.
    """
    methods = _methods(summaries)
    # The cases from the slowest wind to the fastest.
    pairs = sorted((s["rms_common"], i) for i, s in enumerate(summaries))
    rms = [value for value, _ in pairs]
    order = [i for _, i in pairs]
    style = {
        "font.size": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
    with matplotlib.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.6, 2.75), layout="constrained")
        top = 0.0
        for key, label in methods:
            values = [summaries[i]["common_rmse"][key] for i in order]
            top = max(top, max(values))
            ax.plot(
                rms,
                values,
                color=METHOD_COLORS[key],
                lw=1.3,
                marker="o",
                markersize=4.6,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=label,
            )
        ax.set_xlim(0, max(rms) * 1.08)
        ax.set_ylim(0, top * 1.4)
        ax.set_xlabel(f"RMS of the HRRR wind ({summaries[0]['wind_units']})")
        ax.set_ylabel(f"RMSE ({summaries[0]['wind_units']})")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(path)
        plt.close(fig)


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
    shutil.copyfile(folder / "speed_scatter.pdf", GENERATED / "speed_scatter.pdf")
    figure_rmse_against_rms(summaries, GENERATED / "rmse_against_rms.pdf")
    print(f"wrote the comparison in {GENERATED} from {folder}")


if __name__ == "__main__":
    write_paper()

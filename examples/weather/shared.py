"""What the scripts of the weather example share: the cases, the saved fits and the tables.

The data are those of `settings.DATA`, HRRR or GOES, and its name is the folder
of the saved cases and fits and of the figures and tables. The cases are loaded from the
data and saved in that folder of results/ as cases.json and cases.pt, and a script reads
them from there, loading them afresh when the data settings have changed since they were
saved. A fit script saves its fit there in the same
way, as two files such as transport.json and transport.pt. The first holds the time of
the fit, the settings it was made with and what it found for each case. The second holds
the estimated winds. A script that reads a saved file stops if those settings are no
longer the ones in settings.py, so every table and figure is of the cases, the seed and
the settings in that file.
"""

import datetime
import json
import sys
from pathlib import Path

import torch

import settings
import transport

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / settings.DATA
GENERATED = REPO / "paper" / "generated" / settings.DATA

# The name of the data in a figure, and of each scalar.
DATA_NAMES = {"hrrr": "HRRR", "goes": "GOES"}
DATA_NAME = DATA_NAMES[settings.DATA]
SCALAR_NAMES = {"water_vapor": "water vapor", "dewpoint": "dew point"}
SCALAR_NAME = "brightness temperature"
if settings.DATA == "hrrr":
    SCALAR_NAME = SCALAR_NAMES[settings.HRRR["variable"]]
HEADER = "% Written by the scripts in examples/weather. Do not edit: run them again.\n"
# The transport model is this bright orange: the arrows of its estimate, and its dot in the
# figure of the comparison.
TRANSPORT_COLOR = "#ff8c1a"


# ----------------------------------------------------------------------------- cases


def level_label(case):
    """Return a case's level, as in 500 mb with HRRR or band 8 with GOES."""
    if settings.DATA == "hrrr":
        return f"{case['level']} mb"
    return f"band {case['level']}"


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20_12utc_500mb."""
    level = level_label(case).replace(" ", "")
    key = f"{case['date']}_{case['hour']:02d}utc_{level}"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


def case_label(case):
    """Return a case's name in tables and figures, as in 2024-05-20 12 UTC, 500 mb."""
    return f"{case['date']} {case['hour']:02d} UTC, {level_label(case)}"


def case_labels():
    """Return the name of every case, in the order of settings.py."""
    return [case_label(case) for case in settings.CASES]


def figure_labels():
    """Return the date and level of every case, for figures that write the time above each panel."""
    return [f"{case['date']}, {level_label(case)}" for case in settings.CASES]


def load_case(case):
    """Load the scalar and the wind of one case, and print its size and how fast the wind is."""
    name = case_key(case)
    width = case.get("width", settings.WIDTH)
    height = case.get("height", settings.HEIGHT)
    date = f"{case['date']} {case['hour']:02d}:00"
    if settings.DATA == "hrrr":
        scalar, wind = transport.hrrr.load(
            date=date,
            lead=settings.HRRR["lead"],
            hours=settings.HOURS,
            level=case["level"],
            center=case["center"],
            width=width,
            height=height,
            variable=settings.HRRR["variable"],
        )
    else:
        scalar, wind = transport.goes.load(
            date=date,
            hours=settings.HOURS,
            band=case["level"],
            center=case["center"],
            width=width,
            height=height,
        )
        # The derived motion winds are relative to the ground, and the flow is in the
        # satellite's projection, so they are converted to it.
        wind = transport.goes.projected_velocity(wind)
    n_times, n_y, n_x = scalar.points.grid
    n_points = len(scalar.values)
    speed = wind.speed()
    rms = speed.rms()
    highest = speed.values.max().item()
    print(name)
    print(f"  Data points: {n_points:,} ({n_times} times of {n_x} by {n_y})")
    print(f"  Wind RMS: {rms:.2f} {wind.units}")
    print(f"  Wind maximum: {highest:.2f} {wind.units}", flush=True)
    return scalar, wind


def rmse(estimate, wind):
    """Return the RMSE of an estimate against `wind` at the estimate's points."""
    error = estimate - wind
    return error.speed().rms()


# ----------------------------------------------------------------------------- model


def case_smoothness(case):
    """Return the smoothness of the Matérn kernel of a case: its own, or that of MODEL."""
    return case.get("smoothness", settings.MODEL["smoothness"])


def build_model(scalar, smoothness, time_lengthscale_hours):
    """Return the transport GP of a case as settings.py makes it, before any fit.

    Its flow, warp and scale have the sizes of the settings, its kernel has `smoothness`,
    its mean and variance are the scalar's, and its lengthscale of time starts at the
    hours given.
    """
    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **settings.FLOW)
    warp = transport.NeuralWarp(**settings.WARP)
    scale = transport.NeuralScale(**settings.SCALE)
    return transport.TransportGP(
        flow=flow,
        warp=warp,
        scale=scale,
        smoothness=smoothness,
        mean=scalar.mean(),
        variance=scalar.variance(),
        time_lengthscale=time_lengthscale_hours * transport.HOUR,
        noise_variance=settings.MODEL["noise_fraction"] * scalar.variance(),
    )


# ----------------------------------------------------------------------------- settings


def data_settings():
    """Return the settings every fit depends on: the data set's block, and the seed.

    A case's key holds its place, its day, its hour and its level. Its center, its width
    and its height are held beside it.
    """
    chosen = {"DATA": settings.DATA, "SEED": settings.SEED}
    for name, value in settings.DATA_SETTINGS.items():
        if name != "cases":
            chosen[name] = value
    cases = []
    for case in settings.CASES:
        described = {
            "key": case_key(case),
            "center": list(case["center"]),
            "width_km": case.get("width", settings.WIDTH),
            "height_km": case.get("height", settings.HEIGHT),
        }
        cases.append(described)
    chosen["cases"] = cases
    return chosen


def transport_settings():
    """Return the settings a fit of the transport model is made with."""
    chosen = data_settings()
    chosen["FLOW"] = settings.FLOW
    chosen["WARP"] = settings.WARP
    chosen["SCALE"] = settings.SCALE
    chosen["MODEL"] = settings.MODEL
    chosen["smoothness"] = [case_smoothness(case) for case in settings.CASES]
    chosen["FIT"] = settings.FIT
    chosen["PURE"] = settings.PURE
    return chosen


def optical_flow_settings():
    """Return the settings a fit of optical flow is made with."""
    chosen = data_settings()
    chosen["OPTICAL_FLOW"] = settings.OPTICAL_FLOW
    return chosen


# ----------------------------------------------------------------------------- saved fits


def save_fit(name, chosen, cases, estimates):
    """Save a fit in the data's folder of results/, as `name`.json and `name`.pt.

    `chosen` holds the settings the fit was made with, `cases` what it found for each
    case, in the order of the cases, and `estimates` its estimated winds.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    saved = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": chosen,
        "cases": cases,
    }
    with open(RESULTS / f"{name}.json", "w") as file:
        json.dump(saved, file, indent=2)
    torch.save(estimates, RESULTS / f"{name}.pt")
    print(f"saved {name}.json and {name}.pt in {RESULTS}", flush=True)


def load_fit(name, chosen):
    """Return the fit saved as `name`, and its estimated winds.

    `chosen` holds the settings that fit would be made with now. The script stops if
    there is no saved fit, or if it was made with any other setting, and names the script
    to run. The fits read this way are then all of the same cases and the same seed.
    """
    script = f"fit_{name}.py"
    path = RESULTS / f"{name}.json"
    if not path.exists():
        sys.exit(f"There is no saved {path}: run {script}.")
    with open(path) as file:
        saved = json.load(file)
    # A file holds lists where settings.py may hold tuples, so the settings are compared
    # as a file holds them.
    chosen = json.loads(json.dumps(chosen))
    for setting, value in chosen.items():
        if saved["settings"].get(setting) != value:
            sys.exit(f"{setting} in settings.py is not that of {path.name}: run {script}.")
    # The saved cases are samples, Python objects, which this allows.
    estimates = torch.load(RESULTS / f"{name}.pt", weights_only=False)
    print(f"read {path.name}, saved at {saved['time']}", flush=True)
    return saved, estimates


# ----------------------------------------------------------------------------- saved cases


def load_cases():
    """Load every case from the data, save them all, and return the (scalar, wind) of each.

    The cases are saved in the data's folder of results/, as cases.json and cases.pt,
    by their keys. The first file holds the time and the data settings the cases were
    loaded with, and the second the samples.
    """
    samples = {}
    for case in settings.CASES:
        samples[case_key(case)] = load_case(case)
    cases = []
    for key in samples:
        cases.append({"key": key})
    save_fit("cases", data_settings(), cases, samples)
    return samples


def read_cases():
    """Return the (scalar, wind) of each case by its key, from the saved cases.

    The cases are loaded from the data first, and saved, when there are no saved cases or
    the saved ones were loaded with other data settings than those in settings.py now.
    """
    path = RESULTS / "cases.json"
    if path.exists():
        with open(path) as file:
            saved = json.load(file)
        # A file holds lists where settings.py may hold tuples, so the settings are
        # compared as a file holds them.
        if saved["settings"] == json.loads(json.dumps(data_settings())):
            samples = torch.load(RESULTS / "cases.pt", weights_only=False)
            print(f"read cases.pt, saved at {saved['time']}", flush=True)
            return samples
    return load_cases()


# ----------------------------------------------------------------------------- tables


def tabular(align, head, rows):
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


def print_rows(rows):
    """Print rows of cells as a table, every column as wide as its longest cell."""
    widths = []
    for column in range(len(rows[0])):
        widths.append(max(len(row[column]) for row in rows))
    for row in rows:
        cells = []
        for cell, width in zip(row, widths):
            cells.append(cell.ljust(width))
        print("  ".join(cells).rstrip(), flush=True)

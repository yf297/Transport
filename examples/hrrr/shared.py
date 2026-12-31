"""What the scripts of the HRRR example share: the cases, the saved fits and the tables.

A fit script saves its fit in results/hrrr as two files, such as transport.json and
transport.pt. The first holds the time of the fit, the settings it was made with and what
it found for each case. The second holds the estimated winds. A script that reads a saved
fit stops if those settings are no longer the ones in settings.py, so every table and
figure is of the cases, the seed and the settings in that file.
"""

import datetime
import json
import sys
from pathlib import Path

import torch

import settings
import transport

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "hrrr"
GENERATED = REPO / "paper" / "generated" / "hrrr"

# The name of each scalar in a figure.
SCALAR_NAMES = {"water_vapor": "water vapor", "dewpoint": "dew point"}
# The names of the cases, in their order.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HEADER = "% Written by the scripts in examples/hrrr. Do not edit: run them again.\n"
# The transport model is this bright orange: the arrows of its estimate, and its dot in the
# figure of the comparison.
TRANSPORT_COLOR = "#ff8c1a"


# ----------------------------------------------------------------------------- cases


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20_12utc_500mb."""
    key = f"{case['date']}_{case['hour']:02d}utc_{case['level']}mb"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


def case_labels():
    """Return the letter of every case, in the order of settings.py: A, B, C and so on."""
    return list(LETTERS[: len(settings.CASES)])


def load_case(case):
    """Load the scalar and the wind of one case, and print its size and how fast the wind is."""
    name = case_key(case)
    side = case.get("side", settings.SIDE)
    scalar, wind = transport.hrrr.load(
        date=f"{case['date']} {case['hour']:02d}:00",
        lead=settings.LEAD,
        hours=settings.HOURS,
        level=case["level"],
        center=case["center"],
        side=side,
        variable=settings.VARIABLE,
    )
    # The case is loaded on every point of HRRR's grid, and thinned here.
    scalar = scalar.grid_subsample(settings.FACTOR)
    wind = wind.grid_subsample(settings.FACTOR)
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


# ----------------------------------------------------------------------------- settings


def data_settings():
    """Return the settings every fit depends on: the data of the cases, and the seed.

    A case's key holds its place, its day, its hour and its level. Its center and its
    side are held beside it.
    """
    cases = []
    for case in settings.CASES:
        described = {
            "key": case_key(case),
            "center": list(case["center"]),
            "side_km": case.get("side", settings.SIDE),
        }
        cases.append(described)
    return {
        "HOURS": settings.HOURS,
        "LEAD": settings.LEAD,
        "FACTOR": settings.FACTOR,
        "VARIABLE": settings.VARIABLE,
        "SEED": settings.SEED,
        "cases": cases,
    }


def transport_settings():
    """Return the settings a fit of the transport model is made with."""
    chosen = data_settings()
    chosen["FLOW"] = settings.FLOW
    chosen["WARP"] = settings.WARP
    chosen["MODEL"] = settings.MODEL
    chosen["FIT"] = settings.FIT
    chosen["PURE"] = settings.PURE
    return chosen


def optical_flow_settings():
    """Return the settings a fit of optical flow is made with."""
    chosen = data_settings()
    chosen["OPTICAL_FLOW"] = settings.OPTICAL_FLOW
    return chosen


def drift_settings():
    """Return the settings a fit of the drift model is made with."""
    chosen = data_settings()
    chosen["DRIFT"] = settings.DRIFT
    return chosen


# ----------------------------------------------------------------------------- saved fits


def save_fit(name, chosen, cases, estimates):
    """Save a fit in results/hrrr, as `name`.json and `name`.pt.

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
        sys.exit(f"There is no saved fit {path}: run {script}.")
    with open(path) as file:
        saved = json.load(file)
    # A file holds lists where settings.py may hold tuples, so the settings are compared
    # as a file holds them.
    chosen = json.loads(json.dumps(chosen))
    for setting, value in chosen.items():
        if saved["settings"].get(setting) != value:
            sys.exit(f"{setting} in settings.py is not that of {path.name}: run {script}.")
    estimates = torch.load(RESULTS / f"{name}.pt")
    print(f"read {path.name}, saved at {saved['time']}", flush=True)
    return saved, estimates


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

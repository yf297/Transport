"""What the scripts of the HRRR example share: the names of the cases, the model and the results.

`fit_transport.py` fits the transport model to the cases of cases.py with the settings at
its top, and saves the fit in results/hrrr as transport.pt, with the cases, their data and
those settings. Every other script reads that file, so it works on the cases, the data and
the settings of the fit, whatever cases.py and fit_transport.py hold by then. Nothing else
is saved: `fit_pure_transport.py` and `fit_optical_flow.py` write their table and figure
and keep no results. The tables and figures are those of draw.py.
"""

import datetime
import sys
from pathlib import Path

import torch

import transport

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results" / "hrrr"
GENERATED = REPO / "paper" / "generated" / "hrrr"

HEADER = "% Written by the scripts in examples/hrrr. Do not edit: run them again.\n"


# ----------------------------------------------------------------------------- cases


def level_label(case):
    """Return a case's level, as in 500 mb."""
    return f"{case['level']} mb"


def case_key(case):
    """Return a case's name in messages and saved files, as in michigan_2024-05-20_12utc_500mb."""
    level = level_label(case).replace(" ", "")
    key = f"{case['date']}_{case['hour']:02d}utc_{level}"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


def case_label(case):
    """Return a case's name in tables and figures, as in 2024-05-20 12 UTC, 500 mb."""
    return f"{case['date']} {case['hour']:02d} UTC, {level_label(case)}"


def figure_label(case):
    """Return a case's date and level, for figures that write the time above each panel."""
    return f"{case['date']}, {level_label(case)}"


def rmse(estimate, wind):
    """Return the RMSE of an estimate against `wind` at the estimate's points."""
    error = estimate - wind
    return error.speed().rms()


# ----------------------------------------------------------------------------- model


def case_smoothness(case, chosen):
    """Return the smoothness of the kernel of a case: its own, or that of the settings."""
    return case.get("smoothness", chosen["COVARIANCE"]["smoothness"])


def build_model(scalar, smoothness, time_lengthscale_hours, chosen):
    """Return the transport GP of a case as the settings `chosen` make it, before any fit.

    Its flow, warp and scale have the sizes of the settings, its kernel has `smoothness`,
    its mean and variance are the scalar's, its lengthscale of time starts at the hours
    given, and its lengthscale of space at that of the settings.
    """
    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **chosen["FLOW"])
    warp = transport.NeuralWarp(**chosen["WARP"])
    scale = transport.NeuralScale(**chosen["SCALE"])
    return transport.TransportGP(
        flow=flow,
        warp=warp,
        scale=scale,
        smoothness=smoothness,
        mean=scalar.mean(),
        variance=scalar.variance(),
        time_lengthscale=time_lengthscale_hours * transport.HOUR,
        space_lengthscale=chosen["COVARIANCE"]["space_lengthscale_km"] * transport.KM,
        noise_variance=chosen["COVARIANCE"]["noise_fraction"] * scalar.variance(),
    )


def fit_model(scalar, wind, smoothness, time_lengthscale_hours, chosen):
    """Fit the transport model to one case, with this smoothness and starting lengthscale of time.

    An infinite lengthscale of time stays infinite. That is the pure transport model, in
    which the scalar does not change along a trajectory. The seed is set first, so a fit
    depends on no fit before it. Return (gp, estimate, fitted): the fitted model, the
    estimated wind at the points of `wind`, and the fitted values of the covariance.
    """
    torch.manual_seed(chosen["SEED"])
    gp = build_model(scalar, smoothness, time_lengthscale_hours, chosen)
    transport.fit_scalar(gp, scalar, reference=wind, device=chosen["DEVICE"], **chosen["FIT"])
    # The estimate at every point takes a while on the CPU, where the fit left the model.
    gp.flow.to(chosen["DEVICE"])
    estimate = gp.flow.velocity(wind.points)
    gp.flow.cpu()

    fitted = {
        "smoothness": smoothness,
        "time_lengthscale_hours": gp.time_lengthscale / transport.HOUR,
        "space_lengthscale_km": gp.space_lengthscale / transport.KM,
        "noise_variance": gp.noise_variance,
    }
    return gp, estimate, fitted


# ----------------------------------------------------------------------------- saved results


def save_fit(saved):
    """Save the transport fit as transport.pt, and remove the figure of the comparison.

    That figure compared the fit before this one, and perhaps other cases.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    saved["time"] = datetime.datetime.now().isoformat(timespec="seconds")
    torch.save(saved, RESULTS / "transport.pt")
    print(f"saved transport.pt in {RESULTS}", flush=True)
    (GENERATED / "comparison.pdf").unlink(missing_ok=True)


def read_fit():
    """Return the saved transport fit, and stop when there is none."""
    path = RESULTS / "transport.pt"
    if not path.exists():
        sys.exit(f"There is no saved {path}: run fit_transport.py.")
    # The saved cases are samples, Python objects, which this allows.
    saved = torch.load(path, weights_only=False)
    print(f"read transport.pt, saved at {saved['time']}", flush=True)
    return saved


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

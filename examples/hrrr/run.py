"""Fit the HRRR cases, save their results and write them into the paper.

    python examples/hrrr/run.py               fit the cases
    python examples/hrrr/run.py --no-drift    fit the cases, without the drift model
    python examples/hrrr/run.py --look        look at the cases without fitting them

The cases and every setting are in settings.py. The results go to results/hrrr, and
`write.py` then writes the numbers, tables and figures of the paper's HRRR section from
them.

With --look nothing is fit, which takes seconds. It prints the RMS and the maximum of each
case's wind, and writes only the figure of the cases and the table of the cases into the
paper, so that a day can be judged before it is fit. The rest of the section keeps the
last fit until the next run.

With --no-drift the drift model is left out, so the comparison is between optical flow and
the transport model, wherever optical flow has an estimate.
"""

import argparse
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

import settings
import transport
import write
from transport import HOUR, KM, plot

SCALAR_NAMES = {"water_vapor": "Water vapor", "dewpoint": "Dew point"}


def case_key(case):
    """Return a case's name in messages, as in michigan_2024-05-20_0600_500mb."""
    date = case["date"]
    key = f"{date[:10]}_{date[11:13]}{date[14:16]}_{case['level']}mb"
    if case.get("place"):
        place = case["place"].lower().replace(" ", "_")
        key = f"{place}_{key}"
    return key


# ----------------------------------------------------------------------------- fits


def fit_transport(scalar, wind):
    """Fit the transport model to one case.

    Return (estimate, model): the estimated wind at the points of `wind`, and the fitted
    values the paper uses.
    """
    torch.manual_seed(settings.SEED)
    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **settings.FLOW)
    gp = transport.TransportGP(
        flow=flow,
        smoothness=settings.MODEL["smoothness"],
        mean=scalar.mean(),
        variance=scalar.variance(),
        lengthscale=settings.MODEL["lengthscale_km"] * KM,
        time_lengthscale=settings.MODEL["time_lengthscale_hours"] * HOUR,
        noise_variance=settings.MODEL["noise_fraction"] * scalar.variance(),
        lengthscale_per_side=settings.MODEL["lengthscale_per_side"],
    )
    transport.fit_scalar(gp, scalar, reference=wind, device=settings.DEVICE, **settings.FIT)
    estimate = flow.velocity.sample(wind.points, device=settings.DEVICE)

    first_block = flow.blocks[0]
    linear_layers = [layer for layer in first_block if isinstance(layer, torch.nn.Linear)]
    lengthscale = gp.matern.lengthscale[0, 1].item() * flow.scaling.length_scale
    model = {
        "variance": float(gp.variance),
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "lengthscale_km": lengthscale / KM,
        "lengthscale_range_km": [value / KM for value in gp.lengthscale_range],
        "noise_variance": float(gp.noise_variance),
        "smoothness": float(gp.matern.nu),
        "lengthscale_per_side": settings.MODEL["lengthscale_per_side"],
        "min_time_lengthscale_hours": transport.gp._MIN_TIME_LENGTHSCALE / HOUR,
        "n_blocks": len(flow.blocks),
        "hidden": linear_layers[0].out_features,
        "depth": len(linear_layers) - 1,
        "limit": flow.limit,
    }
    return estimate, model


def fit_drift(scalar):
    """Fit the drift model to one case.

    Return (velocity, info): the smoothed velocities at the window centers, and the window
    sizes and the bandwidth the paper uses.
    """
    drift = transport.Drift(
        scalar,
        window_length=settings.DRIFT["window_km"] * KM,
        stride=settings.DRIFT["stride_km"] * KM,
        smoothness=settings.DRIFT["smoothness"],
    )
    drift.fit(
        bandwidth=settings.DRIFT["bandwidth_km"] * KM,
        max_steps=settings.DRIFT["max_steps"],
        chunk=settings.DRIFT["chunk"],
        device=settings.DEVICE,
    )
    info = {
        "half_width": drift.half_width,
        "spacing_km": drift.spacing / KM,
        "center_step": drift.center_step,
        "bandwidth_km": drift.bandwidth / KM,
    }
    return drift.velocity, info


def load_case(case):
    """Load the scalar and the wind of one case, and print how fast the wind is.

    Return them with the case's name, time and region, as a dictionary.
    """
    name = case_key(case)
    side = case.get("side", settings.SIDE)
    scalar, wind = transport.hrrr.load(
        date=case["date"],
        hours=settings.HOURS,
        level=case["level"],
        center=case["center"],
        side=side,
        factor=settings.FACTOR,
        variable=settings.VARIABLE,
    )
    speed = wind.speed()
    rms = speed.rms()
    highest = speed.values.max().item()
    print(f"{name}: wind RMS {rms:.2f}, maximum {highest:.2f} {wind.units}", flush=True)
    return {
        "key": name,
        "date": case["date"],
        "level": case["level"],
        "place": case.get("place"),
        "center": list(case["center"]),
        "side_km": side,
        "scalar": scalar,
        "wind": wind,
    }


def fit_case(data, with_drift):
    """Fit the transport model and the baselines to one loaded case.

    The drift model is fit only if `with_drift`. Return the case with the estimates and
    the fitted values added to it.
    """
    name = data["key"]
    scalar = data["scalar"]
    wind = data["wind"]

    print(f"{name}: transport model", flush=True)
    estimate, model = fit_transport(scalar, wind)

    optical_flow = transport.OpticalFlow(scalar, **settings.OPTICAL_FLOW)
    optical_flow.fit()

    data["estimate"] = estimate
    data["model"] = model
    data["optical_flow"] = optical_flow.velocity
    if with_drift:
        print(f"{name}: drift model", flush=True)
        drift, drift_info = fit_drift(scalar)
        data["drift"] = drift
        data["drift_info"] = drift_info
    return data


# ----------------------------------------------------------------------------- summary


def _rmse(error):
    """Return sqrt(mean |error|^2) over the rows of an `(n, 2)` array."""
    return float(np.sqrt((error**2).sum(axis=1).mean()))


def describe(data):
    """Return the numbers the paper uses for the data of one case, which need no fit."""
    wind = data["wind"]
    speed = wind.speed().values.numpy()
    XY = wind.points.XY.numpy() / KM
    times = np.unique(wind.points.T.numpy())
    labels = [wind.points.time_label(time) for time in times]
    return {
        "key": data["key"],
        "date": data["date"][:10],
        "level": data["level"],
        "place": data["place"],
        "center": data["center"],
        "side_km": data["side_km"],
        "first_time": labels[0].replace(" UTC", ""),
        "last_time": labels[-1].replace(" UTC", ""),
        "middle_time": labels[len(labels) // 2],
        "n_times": len(times),
        "grid": list(wind.points.grid),
        "spacing_km": float(abs(XY[1, 0] - XY[0, 0])),
        "n_points": len(speed),
        "scalar_units": data["scalar"].units,
        "wind_units": wind.units,
        "rms": float(np.sqrt((speed**2).mean())),
    }


def summarize(result):
    """Return the numbers the paper uses for one fitted case, as plain Python values."""
    wind = result["wind"]
    truth = wind.values.numpy()
    error = result["estimate"].at(wind.points).values.numpy() - truth

    # The common set, where every method has an estimate: the window centers of the drift
    # model, or without it the points of optical flow.
    with_drift = "drift" in result
    common = result["optical_flow"].points
    if with_drift:
        common = result["drift"].points
    truth_common = wind.at(common).values.numpy()
    error_common = {
        "tr": result["estimate"].at(common).values.numpy() - truth_common,
        "of": result["optical_flow"].at(common).values.numpy() - truth_common,
    }
    if with_drift:
        error_common["drift"] = result["drift"].values.numpy() - truth_common
    common_rmse = {}
    for key, values in error_common.items():
        common_rmse[key] = _rmse(values)

    model = result["model"]
    summary = describe(result)
    summary["rmse"] = _rmse(error)
    summary["sigma"] = model["variance"] ** 0.5
    summary["time_lengthscale_hours"] = model["time_lengthscale_hours"]
    summary["lengthscale_km"] = model["lengthscale_km"]
    summary["lengthscale_range_km"] = model["lengthscale_range_km"]
    summary["noise_variance"] = model["noise_variance"]
    summary["model"] = model
    if with_drift:
        summary["drift_info"] = result["drift_info"]
    summary["common_grid"] = list(common.grid)
    summary["n_common"] = len(truth_common)
    summary["rms_common"] = _rmse(truth_common)
    summary["common_rmse"] = common_rmse
    return summary


# ----------------------------------------------------------------------------- figures


def figure_estimate(result, path):
    """Draw Figure 2: the HRRR wind and the estimate of one case, at the middle image."""
    fig = plot.samples(
        result["wind"],
        result["estimate"],
        times=settings.HOURS // 2,
        across="samples",
        titles=["HRRR wind", "Estimate"],
    )
    fig.savefig(path)
    plt.close(fig)


def figure_cases(summaries, fields, path):
    """Draw Figure 1: one row per case, the scalar at three images and the wind at one.

    `summaries` and `fields` hold every case, the first with its labels and the second as
    (scalar, wind), and the cases drawn are those of FIGURE_CASES. The scalar is drawn at
    the first, middle and last image and the wind at the middle image. It uses the pieces
    that `transport.plot.samples` draws with, so it looks like the other figures.
    """
    labels = [summaries[position]["tag"] for position in settings.FIGURE_CASES]
    fields = [fields[position] for position in settings.FIGURE_CASES]
    rows = len(fields)
    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            rows,
            4,
            figsize=(plot._PANEL_WIDTH * 4, plot._PANEL_HEIGHT * rows),
            squeeze=False,
            layout="constrained",
            subplot_kw={"projection": fields[0][0].points.proj},
        )
        keys = []
        for row in range(rows):
            scalar, wind = fields[row]
            extent = plot._extent([scalar, wind])
            scale, _ = plot._scales([scalar, wind], False)
            high = plot._high_speed([wind], 95)
            times = scalar.points.T.unique().tolist()
            first = times[0]
            middle = times[len(times) // 2]
            last = times[-1]
            for col, time in enumerate((first, middle, last)):
                ax = axes[row, col]
                plot._map(ax, scalar.points.proj, extent)
                plot._draw_time([ax], [scalar], time, None, extent, [scale], high)
            ax = axes[row, 3]
            plot._map(ax, wind.points.proj, extent)
            plot._draw_time([ax], [wind], middle, None, extent, [None], high)
            colorbar = fig.colorbar(scale, ax=axes[row, :3], shrink=0.8, extend="both")
            colorbar.set_label(f"{SCALAR_NAMES[settings.VARIABLE]} ({scalar.units})")
            # Each case has its own wind speeds, so each row has its own scale arrow beside
            # its wind panel. The room is kept now; the arrow is drawn once the layout is final.
            wind_axes = np.array([[ax]])
            slot = plot._key_slot(fig, wind_axes, [None])
            keys.append((slot, wind_axes, wind, extent, high))
            # The case's name, in bold, left of the row's y labels. It goes on two lines,
            # because on one line it is longer than the row is tall and the layout fails.
            label = labels[row].replace(", ", "\n")
            axes[row, 0].text(
                -0.5,
                0.5,
                label,
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                multialignment="center",
                fontweight="semibold",
            )
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        for slot, wind_axes, wind, extent, high in keys:
            plot._draw_side_key(fig, slot, wind_axes, [wind], [None], extent, high)
        fig.savefig(path)
        plt.close(fig)


# ----------------------------------------------------------------------------- run


def run(with_drift):
    """Fit every case, save the results and the figures, and write them into the paper.

    The drift model is fit only if `with_drift`.
    """
    # Checked before any case is fit, so a wrong position does not cost a whole run.
    for position in settings.FIGURE_CASES:
        if not 0 <= position < len(settings.CASES):
            last = len(settings.CASES) - 1
            raise ValueError(f"FIGURE_CASES must hold positions 0 to {last} in CASES.")
    folder = write.RESULTS
    folder.mkdir(parents=True, exist_ok=True)

    summaries = []
    fields = []
    for position, case in enumerate(settings.CASES):
        data = load_case(case)
        result = fit_case(data, with_drift)
        summaries.append(summarize(result))
        fields.append((result["scalar"], result["wind"]))
        if position == settings.FIGURE_CASES[0]:
            figure_estimate(result, folder / "estimate.pdf")

    # The settings the paper quotes are saved with the results, so that `write.py` can run
    # later without depending on what settings.py holds by then.
    saved = {
        "settings": {
            "HOURS": settings.HOURS,
            "FACTOR": settings.FACTOR,
            "FIT": settings.FIT,
            "FIGURE_CASES": settings.FIGURE_CASES,
        },
        "cases": summaries,
    }
    with open(folder / "results.json", "w") as file:
        json.dump(saved, file, indent=2)

    write.label_cases(summaries)
    figure_cases(summaries, fields, folder / "cases.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


def look():
    """Load every case without fitting it, and write its figure and table into the paper."""
    summaries = []
    fields = []
    for case in settings.CASES:
        data = load_case(case)
        summaries.append(describe(data))
        fields.append((data["scalar"], data["wind"]))

    write.label_cases(summaries)
    folder = write.GENERATED
    folder.mkdir(parents=True, exist_ok=True)
    figure_cases(summaries, fields, folder / "cases.pdf")
    (folder / "cases_table.tex").write_text(write.cases_table(summaries))
    print(f"wrote cases.pdf and cases_table.tex in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the HRRR cases for the paper.")
    parser.add_argument("--look", action="store_true", help="look at the cases without fitting")
    parser.add_argument("--no-drift", action="store_true", help="leave out the drift model")
    arguments = parser.parse_args()
    if arguments.look:
        look()
    else:
        run(with_drift=not arguments.no_drift)

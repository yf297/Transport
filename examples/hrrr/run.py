"""Fit the HRRR cases, save their results and write them into the paper.

    python examples/hrrr/run.py

The cases and every setting are in settings.py. The results go to results/hrrr, and
`write.py` then writes the numbers, tables and figures of the paper's HRRR section from
them.
"""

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
    """Fit the drift model to one case, and choose its bandwidth.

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
        max_steps=settings.DRIFT["max_steps"],
        chunk=settings.DRIFT["chunk"],
        device=settings.DEVICE,
    )
    drift.choose_bandwidth([value * KM for value in settings.BANDWIDTHS_KM])
    info = {
        "half_width": drift.half_width,
        "spacing_km": drift.spacing / KM,
        "center_step": drift.center_step,
        "bandwidth_km": drift.bandwidth / KM,
    }
    return drift.velocity, info


def run_case(case):
    """Load one case and fit the transport model and both baselines to it.

    Return everything the summary and the figures need, as a dictionary.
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
    print(f"{name}: wind RMS {wind.speed().rms():.2f} {wind.units}", flush=True)

    print(f"{name}: transport model", flush=True)
    estimate, model = fit_transport(scalar, wind)

    print(f"{name}: drift model", flush=True)
    drift, drift_info = fit_drift(scalar)

    optical_flow = transport.OpticalFlow(scalar, **settings.OPTICAL_FLOW)
    optical_flow.fit()

    return {
        "key": name,
        "date": case["date"],
        "level": case["level"],
        "place": case.get("place"),
        "center": list(case["center"]),
        "side_km": side,
        "scalar": scalar,
        "wind": wind,
        "estimate": estimate,
        "model": model,
        "drift": drift,
        "drift_info": drift_info,
        "optical_flow": optical_flow.velocity,
    }


# ----------------------------------------------------------------------------- summary


def _rmse(error):
    """Return sqrt(mean |error|^2) over the rows of an `(n, 2)` array."""
    return float(np.sqrt((error**2).sum(axis=1).mean()))


def summarize(result):
    """Return the numbers the paper uses for one case, as plain Python values."""
    wind = result["wind"]
    truth = wind.values.numpy()
    error = result["estimate"].at(wind.points).values.numpy() - truth
    speed = np.linalg.norm(truth, axis=1)
    XY = wind.points.XY.numpy() / KM
    times = np.unique(wind.points.T.numpy())
    labels = [wind.points.time_label(time) for time in times]

    # The common set: the window centers of the drift model, where every method has an estimate.
    common = result["drift"].points
    truth_common = wind.at(common).values.numpy()
    error_common = {
        "tr": result["estimate"].at(common).values.numpy() - truth_common,
        "drift": result["drift"].values.numpy() - truth_common,
        "of": result["optical_flow"].at(common).values.numpy() - truth_common,
    }
    common_rmse = {}
    for key, values in error_common.items():
        common_rmse[key] = _rmse(values)

    model = result["model"]
    return {
        "key": result["key"],
        "date": result["date"][:10],
        "level": result["level"],
        "place": result["place"],
        "center": result["center"],
        "side_km": result["side_km"],
        "first_time": labels[0].replace(" UTC", ""),
        "last_time": labels[-1].replace(" UTC", ""),
        "middle_time": labels[len(labels) // 2],
        "n_times": len(times),
        "grid": list(wind.points.grid),
        "spacing_km": float(abs(XY[1, 0] - XY[0, 0])),
        "n_points": len(truth),
        "scalar_units": result["scalar"].units,
        "wind_units": wind.units,
        "rms": float(np.sqrt((speed**2).mean())),
        "max": float(speed.max()),
        "rmse": _rmse(error),
        "sigma": model["variance"] ** 0.5,
        "time_lengthscale_hours": model["time_lengthscale_hours"],
        "lengthscale_km": model["lengthscale_km"],
        "lengthscale_range_km": model["lengthscale_range_km"],
        "noise_variance": model["noise_variance"],
        "model": model,
        "drift_info": result["drift_info"],
        "common_grid": list(common.grid),
        "n_common": len(truth_common),
        "rms_common": _rmse(truth_common),
        "common_rmse": common_rmse,
    }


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


def figure_cases(fields, labels, path):
    """Draw Figure 1: one row per case, the scalar at three images and the wind at one.

    `fields` is a list of (scalar, wind), and `labels` names each row. The scalar is drawn
    at the first, middle and last image and the wind at the middle image. It uses the
    pieces that `transport.plot.samples` draws with, so it looks like the other figures.
    """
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
            # The case's name, in bold, left of the row's y labels.
            axes[row, 0].text(
                -0.42,
                0.5,
                labels[row],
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
        for slot, wind_axes, wind, extent, high in keys:
            plot._draw_side_key(fig, slot, wind_axes, [wind], [None], extent, high)
        fig.savefig(path)
        plt.close(fig)


# ----------------------------------------------------------------------------- run


def run():
    """Fit every case, save the results and the figures, and write them into the paper."""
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
        result = run_case(case)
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
            "BANDWIDTHS_KM": settings.BANDWIDTHS_KM,
            "FIGURE_CASES": settings.FIGURE_CASES,
        },
        "cases": summaries,
    }
    with open(folder / "results.json", "w") as file:
        json.dump(saved, file, indent=2)

    write.label_cases(summaries)
    shown_fields = [fields[position] for position in settings.FIGURE_CASES]
    shown_labels = [summaries[position]["tag"] for position in settings.FIGURE_CASES]
    figure_cases(shown_fields, shown_labels, folder / "cases.pdf")
    print(f"saved {folder}", flush=True)
    write.write_paper()


if __name__ == "__main__":
    run()

"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import time

import torch

from ..units import HOUR, KM

# The fraction of the steps over which the rates of the warp, the scale, the noise and the
# lengthscale of time ramp up, before their cosine annealing.
_RAMP = 0.1


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    steps=100,
    lr_flow=0.003,
    lr_warp=0.001,
    lr_scale=0.02,
    lr_noise=0.02,
    lr_lengthscales=0.01,
    log_every=5,
    device="cpu",
):
    """Fit every part of `gp` to a scalar by maximum likelihood.

    The fit takes `steps` of Adam, numbered from 1. Each step uses every point if
    `batch_size` is None, and otherwise about `batch_size` points: an equal share at every
    time, at positions drawn at random, afresh at each time. The scalar has the same
    positions at every time, time by time.

    There are five learning rates: `lr_flow` for the flow, `lr_warp` for the warp,
    `lr_scale` for the scale and the ratio, `lr_noise` for the noise variance and
    `lr_lengthscales` for the lengthscales of time and of the rough component. The first
    decays linearly to zero over the steps. The other four ramp up linearly over `_RAMP`
    of the steps, then follow cosine annealing to zero.

    Every `log_every` steps the fit is reported, with the time since it started, the
    spread of the standard deviation and of the rough ratio over the points, and the RMSE
    against the velocity `reference` if there is one. A reference at the points of the
    scalar is scored on the points the step used, and one at other points on all of them.
    """
    gp.to(device)
    gp.train()
    TXY = gp.flow.scaling(scalar.points.TXY.to(device))
    Z = gp.standardize(scalar.values).to(device)
    # The points are time by time, so a position has the same row within every time.
    n_times = len(scalar.points.T.unique())
    n_positions = len(Z) // n_times
    first_rows = torch.arange(n_times) * n_positions
    if batch_size is not None:
        per_time = round(batch_size / n_times)

    scale_parameters = list(gp.scale.parameters()) + list(gp.ratio.parameters())
    noise_parameters = list(gp.likelihood.parameters())
    lengthscale_parameters = [
        gp.log_time_lengthscale,
        gp.log_rough_lengthscale,
        gp.log_rough_time_lengthscale,
    ]
    # The flow has its rate decay linearly from the start. The warp, the scales, the noise
    # and the lengthscales ramp up over `_RAMP` of the steps first, then follow cosine
    # annealing.
    fast = torch.optim.Adam(
        [
            {"params": gp.flow.parameters(), "lr": lr_flow},
        ]
    )
    slow = torch.optim.Adam(
        [
            {"params": gp.warp.parameters(), "lr": lr_warp},
            {"params": scale_parameters, "lr": lr_scale},
            {"params": noise_parameters, "lr": lr_noise},
            {"params": lengthscale_parameters, "lr": lr_lengthscales},
        ]
    )
    optimizers = [fast, slow]
    ramp_steps = round(_RAMP * steps)
    ramp = torch.optim.lr_scheduler.LinearLR(slow, start_factor=0.01, total_iters=ramp_steps)
    annealing = torch.optim.lr_scheduler.CosineAnnealingLR(slow, T_max=steps - ramp_steps)
    schedulers = [
        torch.optim.lr_scheduler.PolynomialLR(fast, total_iters=steps, power=1),
        torch.optim.lr_scheduler.SequentialLR(slow, [ramp, annealing], milestones=[ramp_steps]),
    ]

    print(f"Fitting {len(Z):,} points on {device}, {steps} steps", flush=True)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        for optimizer in optimizers:
            optimizer.zero_grad()
        rows = None
        if batch_size is None:
            loss = gp.loss(TXY, Z)
        else:
            # Drawn on the CPU, so a seed gives the same batches on any device.
            parts = []
            for frame in range(n_times):
                positions = torch.randperm(n_positions)[:per_time]
                parts.append(first_rows[frame] + positions)
            rows = torch.cat(parts, dim=0)
            batch = rows.to(device)
            loss = gp.loss(TXY[batch], Z[batch])
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
        for scheduler in schedulers:
            scheduler.step()

        if log_every and (step % log_every == 0 or step == steps):
            elapsed = time.perf_counter() - started
            print(f"Step {step}, {elapsed:.0f} s")
            _report_gp(gp, scalar, TXY)
            if reference is not None:
                reference_rows = None
                if len(reference.values) == len(Z):
                    reference_rows = rows
                _report_error(gp.flow, reference, reference_rows)
            print(flush=True)

    # The model returns to the CPU, where the results are used.
    gp.cpu()


def _report_gp(gp, scalar, TXY):
    """Print the lengthscales, the noise fraction, and the spreads of the scale and the ratio.

    The noise fraction is the variance of the noise over that of the smooth signal, the
    same at every point. The standard deviation and the rough ratio are at the points
    `TXY (N, 3)` of the scalar, in model units, and their 5th, 50th and 95th percentiles
    show how much they vary.
    """
    time = _time(gp.time_lengthscale, scalar.points)
    rough_time = _time(gp.rough_time_lengthscale, scalar.points)
    rough = _quantity(gp.rough_lengthscale, scalar.points.length_units)
    if scalar.points.length_units == "m":
        rough = _quantity(gp.rough_lengthscale / KM, "km")
    print(f"  Lengthscale in time: {time}")
    print(f"  Rough lengthscales: {rough} in space, {rough_time} in time")
    print(f"  Noise fraction: {gp.likelihood.noise.item():.4g}")
    sd = _spread(gp.standard_deviation(TXY), scalar.units)
    ratio = _spread(gp.rough_ratio(TXY), None)
    print(f"  Standard deviation at the 5th, 50th and 95th percentiles: {sd}")
    print(f"  Rough ratio at the 5th, 50th and 95th percentiles: {ratio}")


def _time(value, points):
    """Return the text for a time in the units of `points`, in hours when they are seconds."""
    if points.time_units == "s":
        return _quantity(value / HOUR, "hours")
    return _quantity(value, points.time_units)


def _spread(values, units):
    """Return the text of the 5th, 50th and 95th percentiles of `values (N,)`, with units."""
    levels = torch.tensor([0.05, 0.5, 0.95], device=values.device)
    low, middle, high = torch.quantile(values, levels).tolist()
    spread = f"{low:.4g}, {middle:.4g}, {high:.4g}"
    if units is not None:
        spread = f"{spread} {units}"
    return spread


def _report_error(flow, reference, rows):
    """Print the RMS of the reference and the vector RMSE, overall and at each time.

    `rows` holds the points of the step's batch, or None when the step used every point.
    """
    if rows is not None:
        points = reference.points.replace(reference.points.TXY[rows], None)
        reference = reference.replace(points, reference.values[rows])
    estimate = flow.velocity(reference.points)
    speed = reference.speed()
    error = (reference - estimate).speed()
    print(f"  Vector RMSE: {_quantity(error.rms(), reference.units)}")
    times = reference.points.T.unique().tolist()
    # The time column is as wide as its labels, so that the columns line up.
    width = len(reference.points.time_label(times[-1]))
    print(f"  {'time':<{width}} |   RMS |  RMSE")
    for frame, time in enumerate(times):
        label = reference.points.time_label(time)
        speed_rms = speed.frames(frame).rms()
        error_rms = error.frames(frame).rms()
        print(f"  {label:<{width}} | {speed_rms:5.2f} | {error_rms:5.2f}")


def _quantity(value, units):
    """Return the text for a value with its units, if it has any."""
    if units is None:
        return f"{value:.4g}"
    return f"{value:.4g} {units}"

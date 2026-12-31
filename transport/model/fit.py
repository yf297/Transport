"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import time

import torch

from ..units import HOUR

# The fraction of the steps over which the rates of the warp, the scale, the noise and the
# lengthscale of time ramp up, before their cosine annealing.
_RAMP = 0.1
# After the first stage, the noise is multiplied by this, so that the likelihood is not
# already sharp around the flow at rest, and the warp and the scale are refined at this
# fraction of their rates.
_NOISE_INFLATION = 10
_REFINING_FRACTION = 0.1


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    spatial_steps=0,
    steps=100,
    lr_flow=0.003,
    lr_space=0.001,
    lr_scale=0.02,
    lr_noise=0.02,
    lr_time=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow, the warp, the scale and the noise of `gp` to a scalar by maximum likelihood.

    The fit has two stages of Adam, with steps numbered from 1. The first stage takes
    `spatial_steps` on the first time alone, where the flow is the identity, and trains the
    warp, the scale and the noise. The second takes `steps` on every time and trains
    everything. It starts with the noise of the first stage times
    `_NOISE_INFLATION`, and refines the warp and the scale at `_REFINING_FRACTION` of
    their rates. With `spatial_steps` of 0 there is no first stage, and the second starts
    from the model as given.

    Each step uses every point of its times if `batch_size` is None, and otherwise about
    `batch_size` points: an equal share at every time, at positions drawn at random, afresh
    at each time. The scalar has the same positions at every time, time by time.

    There are five learning rates: `lr_flow` for the flow, `lr_space` for the warp,
    `lr_scale` for the scale, `lr_noise` for the noise variance and `lr_time` for the
    lengthscale of time. The first decays linearly to zero over the steps. The other four
    ramp up linearly over `_RAMP` of a stage's steps, then follow cosine annealing to zero.

    Every `log_every` steps the fit is reported, with the time since it started, the
    spread of the standard deviation over the points, and the RMSE against the velocity
    `reference` if there is one. A reference at the points of the scalar is scored on the
    points the step used, and one at other points on all of them. The first stage reports
    no error, since the flow is not fit yet.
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
    noise_parameters = list(gp.likelihood.parameters())
    time_parameters = [gp.log_time_lengthscale]

    if spatial_steps > 0:
        slow = torch.optim.Adam(
            [
                {"params": gp.warp.parameters(), "lr": lr_space},
                {"params": gp.scale.parameters(), "lr": lr_scale},
                {"params": noise_parameters, "lr": lr_noise},
            ]
        )
        scheduler = _ramp_then_anneal(slow, spatial_steps)
        print(
            f"Fitting the warp, the scale and the noise to the {n_positions:,} points of the "
            f"first time on {device}, {spatial_steps} steps",
            flush=True,
        )
        started = time.perf_counter()
        for step in range(1, spatial_steps + 1):
            slow.zero_grad()
            # The rows of the first time, all of them or `batch_size` drawn on the CPU.
            rows = torch.arange(n_positions)
            if batch_size is not None:
                rows = torch.randperm(n_positions)[:batch_size]
            batch = rows.to(device)
            loss = gp.loss(TXY[batch], Z[batch])
            loss.backward()
            slow.step()
            scheduler.step()

            if log_every and (step % log_every == 0 or step == spatial_steps):
                elapsed = time.perf_counter() - started
                print(f"Step {step}, {elapsed:.0f} s")
                _report_gp(gp, scalar, TXY)
                print(flush=True)

        gp.likelihood.noise = _NOISE_INFLATION * gp.likelihood.noise.item()
        lr_space = _REFINING_FRACTION * lr_space
        lr_scale = _REFINING_FRACTION * lr_scale

    # The flow has its rate decay linearly from the start. The warp, the scale, the noise
    # and the lengthscale of time ramp up over `_RAMP` of the steps first, then follow
    # cosine annealing.
    fast = torch.optim.Adam(
        [
            {"params": gp.flow.parameters(), "lr": lr_flow},
        ]
    )
    slow = torch.optim.Adam(
        [
            {"params": gp.warp.parameters(), "lr": lr_space},
            {"params": gp.scale.parameters(), "lr": lr_scale},
            {"params": noise_parameters, "lr": lr_noise},
            {"params": time_parameters, "lr": lr_time},
        ]
    )
    optimizers = [fast, slow]
    schedulers = [
        torch.optim.lr_scheduler.PolynomialLR(fast, total_iters=steps, power=1),
        _ramp_then_anneal(slow, steps),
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


def _ramp_then_anneal(optimizer, steps):
    """Return the scheduler that ramps the rates up over `_RAMP` of the steps, then anneals them."""
    ramp_steps = round(_RAMP * steps)
    ramp = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=ramp_steps)
    annealing = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps - ramp_steps)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [ramp, annealing],
        milestones=[ramp_steps],
    )


def _report_gp(gp, scalar, TXY):
    """Print the lengthscale of time, the noise fraction, and the spread of the standard deviation.

    The noise fraction is the variance of the noise over that of the signal, the same at
    every point. The standard deviation is at the points `TXY (N, 3)` of the scalar, in
    model units, and its 5th, 50th and 95th percentiles show how much it varies.
    """
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    print(f"  Lengthscale in time: {time}")
    print(f"  Noise fraction: {gp.likelihood.noise.item():.4g}")
    sd = gp.standard_deviation(TXY)
    levels = torch.tensor([0.05, 0.5, 0.95], device=sd.device)
    low, middle, high = torch.quantile(sd, levels).tolist()
    spread = f"{low:.4g}, {middle:.4g}, {high:.4g}"
    if scalar.units is not None:
        spread = f"{spread} {scalar.units}"
    print(f"  Standard deviation at the 5th, 50th and 95th percentiles: {spread}")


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

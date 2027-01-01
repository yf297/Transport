"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import time

import torch

from ..units import HOUR

# The rates fall by this factor when the likelihood has not improved for this many steps,
# and the first steps end when their rates are below this fraction of their start.
_PLATEAU_FACTOR = 0.5
_PLATEAU_PATIENCE = 10
_PLATEAU_FLOOR = 0.01
# After the first steps, the warp and the scale train at this fraction of their rates.
_LATER_FRACTION = 0.5
# The number of batches drawn before the fit and kept, on which the likelihood is followed.
_FIXED_BATCHES = 5


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    first_steps=0,
    steps=100,
    lr_flow=0.003,
    lr_warp=0.001,
    lr_scale=0.02,
    lr_noise=0.02,
    lr_time=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow, the warp, the scale and the noise of `gp` to a scalar by maximum likelihood.

    The fit takes `first_steps` of Adam on the first image alone, then `steps` on every
    image, each numbered from 1. The first steps fit the warp and the scale, at rates
    `lr_warp` and `lr_scale`, where the flow is the identity; 0 skips them. Those rates
    fall by `_PLATEAU_FACTOR` whenever the likelihood on the fixed batches below has not
    improved for `_PLATEAU_PATIENCE` steps, and the first steps end before `first_steps`
    once they are below `_PLATEAU_FLOOR` of their start. A first step uses every point of
    the first image if `batch_size` is None, and otherwise `batch_size` of its points,
    drawn at random at each step.

    The steps after fit every part. Each uses every point if `batch_size` is None, and
    otherwise about `batch_size` points: an equal share at every time, at positions drawn
    at random, afresh at each time. The scalar has the same positions at every time, time
    by time. There are five learning rates: `lr_flow` for the flow, `lr_warp` for the
    warp, `lr_scale` for the scale, `lr_noise` for the noise variance and `lr_time` for
    the lengthscale of time. After first steps, the warp and the scale continue at
    `_LATER_FRACTION` of their rates, with the moments of Adam they had. All five fall by
    `_PLATEAU_FACTOR` whenever the likelihood on the fixed batches has not improved for
    `_PLATEAU_PATIENCE` steps.

    Every `log_every` steps the fit is reported, with the time since it started, the log
    likelihood per point averaged over `_FIXED_BATCHES` batches drawn before the fit and
    kept, so that it is followed on the same points throughout, the spread of the standard
    deviation over the points, and the RMSE against the velocity `reference` if there is
    one. A reference at the points of the scalar is scored on the points the step used,
    and one at other points on all of them.
    """
    gp.to(device)
    gp.train()
    TXY = gp.flow.scaling(scalar.points.TXY.to(device))
    Z = gp.standardize(scalar.values).to(device)
    # The points are time by time, so a position has the same row within every time, and
    # the first image holds the first rows.
    n_times = len(scalar.points.T.unique())
    n_positions = len(Z) // n_times
    first_rows = torch.arange(n_times) * n_positions
    # The batches the likelihood is followed on: every point when every step uses every
    # point, and otherwise batches drawn like a step's and kept.
    fixed = [torch.arange(len(Z), device=device)]
    fixed_first = [torch.arange(n_positions, device=device)]
    if batch_size is not None:
        per_time = round(batch_size / n_times)
        fixed = []
        fixed_first = []
        for _ in range(_FIXED_BATCHES):
            fixed.append(_draw_batch(n_times, n_positions, first_rows, per_time).to(device))
            fixed_first.append(_draw_batch(1, n_positions, first_rows, batch_size).to(device))

    if first_steps > 0:
        first = torch.optim.Adam(
            [
                {"params": gp.warp.parameters(), "lr": lr_warp},
                {"params": gp.scale.parameters(), "lr": lr_scale},
            ]
        )
        # The rates fall by the factor whenever the likelihood on the fixed batches has
        # not improved for the patience, and the first steps end once they are below the
        # floor.
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            first,
            factor=_PLATEAU_FACTOR,
            patience=_PLATEAU_PATIENCE,
        )
        header = f"Fitting the warp and the scale on the first image, {first_steps} steps at most"
        print(header, flush=True)
        started = time.perf_counter()
        for step in range(1, first_steps + 1):
            first.zero_grad()
            if batch_size is None:
                loss = gp.loss(TXY[:n_positions], Z[:n_positions])
            else:
                batch = _draw_batch(1, n_positions, first_rows, batch_size).to(device)
                loss = gp.loss(TXY[batch], Z[batch])
            loss.backward()
            first.step()
            likelihood = _likelihood(gp, TXY, Z, fixed_first)
            plateau.step(-likelihood)
            fraction = first.param_groups[0]["lr"] / lr_warp
            ended = fraction < _PLATEAU_FLOOR

            if log_every and (step % log_every == 0 or step == first_steps or ended):
                elapsed = time.perf_counter() - started
                print(f"First step {step}, {elapsed:.0f} s")
                print(f"  Log likelihood per point on the fixed batches: {likelihood:.5g}")
                print(f"  Rates at {fraction:.3g} of their start")
                _report_gp(gp, scalar, TXY)
                print(flush=True)
            if ended:
                break
        lr_warp = _LATER_FRACTION * lr_warp
        lr_scale = _LATER_FRACTION * lr_scale

    noise_parameters = list(gp.likelihood.parameters())
    time_parameters = [gp.log_time_lengthscale]
    optimizer = torch.optim.Adam(
        [
            {"params": gp.flow.parameters(), "lr": lr_flow},
            {"params": gp.warp.parameters(), "lr": lr_warp},
            {"params": gp.scale.parameters(), "lr": lr_scale},
            {"params": noise_parameters, "lr": lr_noise},
            {"params": time_parameters, "lr": lr_time},
        ]
    )
    if first_steps > 0:
        # The warp and the scale keep their moments from the first steps, so their first
        # steps here are sized by those rather than by one gradient.
        for parameter in list(gp.warp.parameters()) + list(gp.scale.parameters()):
            optimizer.state[parameter] = first.state[parameter]
    # Every rate falls by the factor whenever the likelihood on the fixed batches has not
    # improved for the patience.
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=_PLATEAU_FACTOR,
        patience=_PLATEAU_PATIENCE,
    )

    print(f"Fitting {len(Z):,} points on {device}, {steps} steps", flush=True)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        rows = None
        if batch_size is None:
            loss = gp.loss(TXY, Z)
        else:
            rows = _draw_batch(n_times, n_positions, first_rows, per_time)
            batch = rows.to(device)
            loss = gp.loss(TXY[batch], Z[batch])
        loss.backward()
        optimizer.step()
        likelihood = _likelihood(gp, TXY, Z, fixed)
        plateau.step(-likelihood)
        fraction = optimizer.param_groups[0]["lr"] / lr_flow

        if log_every and (step % log_every == 0 or step == steps):
            elapsed = time.perf_counter() - started
            print(f"Step {step}, {elapsed:.0f} s")
            print(f"  Log likelihood per point on the fixed batches: {likelihood:.5g}")
            print(f"  Rates at {fraction:.3g} of their start")
            _report_gp(gp, scalar, TXY)
            if reference is not None:
                reference_rows = None
                if len(reference.values) == len(Z):
                    reference_rows = rows
                _report_error(gp.flow, reference, reference_rows)
            print(flush=True)

    # The model returns to the CPU, where the results are used.
    gp.cpu()


def _draw_batch(n_times, n_positions, first_rows, per_time):
    """Return the rows of a batch: `per_time` positions drawn at random at every time.

    The rows are drawn on the CPU, so a seed gives the same batches on any device.
    """
    parts = []
    for frame in range(n_times):
        positions = torch.randperm(n_positions)[:per_time]
        parts.append(first_rows[frame] + positions)
    return torch.cat(parts, dim=0)


def _likelihood(gp, TXY, Z, batches):
    """Return the log likelihood per point, averaged over the `batches` of rows of the points."""
    total = 0.0
    with torch.no_grad():
        for batch in batches:
            total = total - gp.loss(TXY[batch], Z[batch]).item()
    return total / len(batches)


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

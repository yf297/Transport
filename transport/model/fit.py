"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import time

import torch

from ..units import HOUR, KM

# The rates fall by this factor when the likelihood has not improved for this many steps,
# and the fit ends when its rates are below this fraction of their start.
_PLATEAU_FACTOR = 0.7
_PLATEAU_PATIENCE = 10
_PLATEAU_FLOOR = 0.01
# After a fall, this many steps pass before the likelihood is watched again.
_PLATEAU_COOLDOWN = 2
# The likelihood per point has improved when it is above its best by this much.
_PLATEAU_THRESHOLD = 1e-3
# The number of batches drawn before the fit and kept, on which the likelihood is followed.
_FIXED_BATCHES = 5


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    steps=100,
    lr_flow=0.005,
    lr_warp=0.005,
    lr_scale=0.03,
    lr_noise=0.01,
    lr_time=0.02,
    lr_space=0.03,
    log_every=50,
    device="cpu",
):
    """Fit the flow, the warp, the scale and the noise of `gp` to a scalar by maximum likelihood.

    The fit takes `steps` of Adam, numbered from 1, and every step fits every part. A step
    uses every point if `batch_size` is None, and otherwise about `batch_size` points: an
    equal share at every time, at positions drawn at random, afresh at each time. The
    scalar has the same positions at every time, time by time. There are six learning
    rates: `lr_flow` for the flow, `lr_warp` for the warp, `lr_scale` for the scale,
    `lr_noise` for the noise variance, `lr_time` for the lengthscale of time and `lr_space`
    for the lengthscale of space. All six fall by `_PLATEAU_FACTOR` whenever the likelihood
    on the fixed batches below has not improved for `_PLATEAU_PATIENCE` steps, and the steps
    end before `steps` once they are below `_PLATEAU_FLOOR` of their start. The likelihood
    has improved when it is above its best by `_PLATEAU_THRESHOLD`, and after a fall the
    rates hold for `_PLATEAU_COOLDOWN` steps before the likelihood is watched again.

    Every `log_every` steps the fit is reported, with the time since it started, the log
    likelihood per point averaged over `_FIXED_BATCHES` batches drawn before the fit and
    kept, so that it is followed on the same points throughout, the lengthscale of time,
    the noise fraction, and the RMSE against the velocity `reference` if there is one. A
    reference at the points of the scalar is scored on the points the step used, and one
    at other points on all of them.
    """
    gp.to(device)
    gp.train()
    TXY = gp.flow.scaling(scalar.points.TXY.to(device))
    Z = gp.standardize(scalar.values).to(device)
    # The points are time by time, so a position has the same row within every time.
    n_times = len(scalar.points.T.unique())
    n_positions = len(Z) // n_times
    first_rows = torch.arange(n_times) * n_positions
    # The batches the likelihood is followed on: every point when every step uses every
    # point, and otherwise batches drawn like a step's and kept.
    fixed = [torch.arange(len(Z), device=device)]
    if batch_size is not None:
        per_time = round(batch_size / n_times)
        fixed = []
        for _ in range(_FIXED_BATCHES):
            fixed.append(_draw_batch(n_times, n_positions, first_rows, per_time).to(device))

    noise_parameters = list(gp.likelihood.parameters())
    time_parameters = [gp.log_time_lengthscale]
    space_parameters = [gp.log_space_lengthscale]
    optimizer = torch.optim.Adam(
        [
            {"params": gp.flow.parameters(), "lr": lr_flow},
            {"params": gp.warp.parameters(), "lr": lr_warp},
            {"params": gp.scale.parameters(), "lr": lr_scale},
            {"params": noise_parameters, "lr": lr_noise},
            {"params": time_parameters, "lr": lr_time},
            {"params": space_parameters, "lr": lr_space},
        ]
    )
    # Every rate falls by the factor whenever the likelihood on the fixed batches has not
    # improved for the patience.
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=_PLATEAU_FACTOR,
        patience=_PLATEAU_PATIENCE,
        threshold=_PLATEAU_THRESHOLD,
        threshold_mode="abs",
        cooldown=_PLATEAU_COOLDOWN,
    )

    print(f"Fitting {len(Z):,} points on {device}, {steps} steps at most", flush=True)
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
        ended = fraction < _PLATEAU_FLOOR

        if log_every and (step % log_every == 0 or step == steps or ended):
            elapsed = time.perf_counter() - started
            print(f"Step {step}, {elapsed:.0f} s")
            print(f"  Log likelihood per point on the fixed batches: {likelihood:.5g}")
            print(f"  Rates at {fraction:.3g} of their start")
            _report_gp(gp, scalar)
            if reference is not None:
                reference_rows = None
                if len(reference.values) == len(Z):
                    reference_rows = rows
                _report_error(gp.flow, reference, reference_rows)
            print(flush=True)
        if ended:
            break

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


def _report_gp(gp, scalar):
    """Print the lengthscales of time and of space, and the noise fraction.

    The noise fraction is the variance of the noise over that of the signal, the same at
    every point.
    """
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    print(f"  Lengthscale in time: {time}")
    space = _quantity(gp.space_lengthscale, scalar.points.length_units)
    if scalar.points.length_units == "m":
        space = _quantity(gp.space_lengthscale / KM, "km")
    print(f"  Lengthscale in space: {space}")
    print(f"  Noise fraction: {gp.likelihood.noise.item():.4g}")


def _report_error(flow, reference, rows):
    """Print the vector RMSE of the flow against the reference velocity.

    `rows` holds the points of the step's batch, or None when the step used every point.
    """
    if rows is not None:
        points = reference.points.replace(reference.points.TXY[rows], None)
        reference = reference.replace(points, reference.values[rows])
    estimate = flow.velocity(reference.points)
    error = (reference - estimate).speed()
    print(f"  Vector RMSE: {_quantity(error.rms(), reference.units)}")


def _quantity(value, units):
    """Return the text for a value with its units, if it has any."""
    if units is None:
        return f"{value:.4g}"
    return f"{value:.4g} {units}"

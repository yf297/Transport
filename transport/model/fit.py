"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import math

import torch

from ..units import HOUR


def fit_scalar(
    gp,
    scalar,
    reference=None,
    spatial_batch_size=None,
    max_steps=100,
    lr_flow=0.004,
    lr_space=0.002,
    lr_variance=0.05,
    lr_time=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow, the warp and the covariance of `gp` to a scalar by maximum likelihood.

    The fit takes `max_steps` steps of Adam, numbered from 1. Each step uses every point
    if `spatial_batch_size` is None, and otherwise about `spatial_batch_size` positions
    drawn at random, at every time. The scalar has the same positions at every time, time
    by time. On a grid, the positions are one from every cell of a lattice of square cells
    laid over it, so a batch covers the region evenly; the number of cells is near
    `spatial_batch_size`. Otherwise they are any `spatial_batch_size` positions.

    There are four learning rates: `lr_flow` for the flow, `lr_space` for the warp,
    `lr_variance` for the variance and the noise variance together, and `lr_time` for the
    lengthscale of time.

    Every `log_every` steps the fit is reported, with the RMSE against the velocity
    `reference` if there is one. The reference is at the points of the scalar, and that
    RMSE is of the points the step used.
    """
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    # The points are time by time, so a position has the same row within every time.
    n_times = len(scalar.points.T.unique())
    n_positions = len(Z) // n_times
    first_rows = torch.arange(n_times) * n_positions

    gp.to(device)
    gp.train()
    variance_parameters = list(gp.covar_module.parameters(recurse=False))
    noise_parameters = list(gp.likelihood.parameters())
    time_parameters = [gp.log_time_lengthscale]
    groups = [
        {"params": gp.flow.parameters(), "name": "flow", "lr": lr_flow},
        {"params": gp.warp.parameters(), "name": "space", "lr": lr_space},
        {"params": variance_parameters + noise_parameters, "name": "variance", "lr": lr_variance},
        {"params": time_parameters, "name": "time", "lr": lr_time},
    ]
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_steps, power=1)

    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        rows = None
        if spatial_batch_size is None:
            loss = gp.loss(TXY, Z)
        else:
            # Drawn on the CPU, so a seed gives the same batches on any device.
            positions = _positions(scalar.points, n_positions, spatial_batch_size)
            rows = (first_rows[:, None] + positions[None, :]).flatten()
            batch = rows.to(device)
            loss = gp.loss(TXY[batch], Z[batch])
        loss.backward()
        optimizer.step()
        scheduler.step()

        if log_every and (step % log_every == 0 or step == max_steps):
            print(f"Step {step}")
            _report_rates(optimizer)
            _report_gp(gp, scalar)
            if reference is not None:
                _report_error(gp.flow, reference, rows)
            print(flush=True)

    # The model returns to the CPU, where the results are used.
    gp.cpu()


def _positions(points, n_positions, count):
    """Return the rows, within one time, of about `count` positions drawn at random.

    On a grid, the positions are one from every cell of a lattice of square cells, each
    at a random place in its cell. The cells are `side` grid points wide, so that there
    are about `count` of them, and those at the far edges are narrower.
    """
    if points.grid is None:
        return torch.randperm(n_positions)[:count]
    n_y = points.grid[1]
    n_x = points.grid[2]
    side = max(1, round(math.sqrt(n_positions / count)))
    first_y = torch.arange(0, n_y, side)
    first_x = torch.arange(0, n_x, side)
    width_y = (n_y - first_y).clamp(max=side)
    width_x = (n_x - first_x).clamp(max=side)
    shape = (len(first_y), len(first_x))
    y = first_y[:, None] + (torch.rand(shape) * width_y[:, None]).long()
    x = first_x[None, :] + (torch.rand(shape) * width_x[None, :]).long()
    return (y * n_x + x).flatten()


def _report_rates(optimizer):
    """Print the current learning rate of each group of parameters, one to a line."""
    print("  Learning rates")
    for group in optimizer.param_groups:
        print(f"    {group['name']}: {group['lr']:.2g}")


def _report_gp(gp, scalar):
    """Print the lengthscale of time, and the noise as a fraction of the starting variance."""
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    print(f"  Lengthscale in time: {time}")
    print(f"  Noise fraction: {gp.likelihood.noise.item():.4g}")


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

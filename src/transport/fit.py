"""Fit of a transport GP to a scalar sample.

The fit takes `max_steps` steps of Adam on batches of points, drawn anew at every step,
and step 0 only reports the starting values. Every learning rate starts at its largest
value and falls in a straight line, which is a polynomial decay of power 1, to reach zero
after the last step.
"""

import math

import torch

from .gp import exact
from .units import HOUR, KM


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    batches_per_step=1,
    sampling="random",
    max_steps=100,
    lr_flow=0.004,
    lr_covariance=0.01,
    lr_noise=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow and the covariance of `gp` to a scalar by maximum likelihood.

    Each step averages the gradient over `batches_per_step` batches of `batch_size` points,
    where None takes all of them. With `sampling` "random" they are any points. With
    "stratified" they come from a regular grid, spread evenly in space, with the same
    positions at every time. The velocity sample `reference` is only compared with the
    estimate in the report, every `log_every` steps.
    """
    if sampling not in ("random", "stratified"):
        raise ValueError(f'The sampling must be "random" or "stratified", not {sampling!r}.')
    if sampling == "stratified" and scalar.points.grid is None:
        raise ValueError("Stratified sampling needs a scalar on a regular grid.")
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    if batch_size is None:
        batch_size = len(Z)
    if sampling == "stratified":
        n_times, n_y, n_x = scalar.points.grid
        # Every pixel is taken at all times, so this rounds the batch down to whole pixels.
        n_pixels = min(batch_size // n_times, n_y * n_x)
        if n_pixels == 0:
            raise ValueError(f"A stratified batch needs at least {n_times} points, one per time.")

    gp.to(device)
    gp.train()
    groups = [
        {"params": gp.flow.parameters(), "name": "flow", "lr": lr_flow},
        {"params": gp.covar_module.parameters(), "name": "covariance", "lr": lr_covariance},
        {"params": gp.likelihood.parameters(), "name": "noise", "lr": lr_noise},
    ]
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_steps, power=1)

    try:
        with exact():
            for step in range(max_steps + 1):
                if step > 0:
                    optimizer.zero_grad()
                    for batch in range(batches_per_step):
                        if sampling == "stratified":
                            rows = _stratified_rows(
                                scalar.points.grid,
                                n_pixels,
                                torch.default_generator,
                            )
                            rows = rows.to(device)
                        else:
                            rows = torch.randperm(len(Z), device=device)[:batch_size]
                        loss = gp.loss(TXY[rows], Z[rows]) / batches_per_step
                        loss.backward()
                    optimizer.step()
                    scheduler.step()

                if log_every and (step % log_every == 0 or step == max_steps):
                    loss = gp.negative_log_likelihood(
                        scalar,
                        batch_size=batch_size,
                        device=device,
                    )
                    print(f"Step {step}")
                    _report_rates(optimizer)
                    print(f"  Negative log likelihood per point: {loss:.4g}")
                    _report_gp(gp, scalar)
                    if reference is not None:
                        _report_error(gp.flow.velocity, reference, device)
                    print(flush=True)
    finally:
        # Return the model to the CPU even when training is interrupted.
        gp.cpu()


def _stratified_rows(grid, n_pixels, generator):
    """Return the rows of `n_pixels` pixels at every time, spread evenly over a regular grid.

    The y-x grid is cut into at least `n_pixels` nearly square cells that cover all of it.
    Each cell gives one random pixel, and random pixels are dropped to leave `n_pixels`.
    `grid` is (n_times, n_y, n_x), with x varying fastest.
    """
    n_times, n_y, n_x = grid
    cells_y = math.ceil(math.sqrt(n_pixels * n_y / n_x))
    cells_x = math.ceil(n_pixels / cells_y)
    # Whole numbers spaced evenly from 0 to the width of the grid, so no cell is empty.
    edges_y = torch.arange(cells_y + 1) * n_y // cells_y
    edges_x = torch.arange(cells_x + 1) * n_x // cells_x
    corner_y, corner_x = torch.meshgrid(edges_y[:-1], edges_x[:-1], indexing="ij")
    height, width = torch.meshgrid(edges_y.diff(), edges_x.diff(), indexing="ij")
    y = corner_y + (height * torch.rand(cells_y, cells_x, generator=generator)).long()
    x = corner_x + (width * torch.rand(cells_y, cells_x, generator=generator)).long()
    pixels = (y * n_x + x).reshape(-1)
    kept = torch.randperm(len(pixels), generator=generator)[:n_pixels]
    first_rows = n_y * n_x * torch.arange(n_times)
    return (first_rows[:, None] + pixels[kept][None, :]).reshape(-1)


def _report_rates(optimizer):
    """Print the current learning rate of each group of parameters."""
    rates = []
    for group in optimizer.param_groups:
        rates.append(f"{group['name']} {group['lr']:.2g}")
    print(f"  Learning rates: {', '.join(rates)}")


def _report_gp(gp, scalar):
    """Print the parameters of the GP in the units of the data."""
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    squared_units = None
    if scalar.units is not None:
        squared_units = f"({scalar.units})^2"
    total_variance = gp.variance + gp.noise_variance
    noise_percent = 100 * gp.noise_variance / total_variance
    print(f"  Variance: {_quantity(gp.variance, squared_units)}")
    print(f"  Noise: {noise_percent:.3g}% of the total variance")
    low, high = gp.amplitude_range
    print(f"  Amplitude: from {low:.3g} to {high:.3g}")
    low, high = gp.lengthscale_range
    length_units = scalar.points.length_units
    if length_units == "m":
        low = low / KM
        high = high / KM
        length_units = "km"
    print(f"  Lengthscale in space: from {low:.4g} to {_quantity(high, length_units)}")
    print(f"  Lengthscale in time: {time}")


def _report_error(velocity, reference, device):
    """Print the RMS of the reference and the vector RMSE, overall and at each time."""
    estimate = velocity.sample(reference.points, device=device)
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

"""Fit of a transport GP to a scalar sample.

The fit takes `max_steps` steps of Adam on batches of points, drawn anew at every step,
and step 0 only reports the starting values. A batch takes the pixels nearest to scrambled
Sobol points, each at every time. Every learning rate starts at its largest value and falls
in a straight line, which is a polynomial decay of power 1, to reach zero after the last
step.
"""

import torch

from .gp import exact
from .units import HOUR, KM


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    max_steps=100,
    lr_flow=0.004,
    lr_covariance=0.01,
    lr_noise=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow and the covariance of `gp` to a scalar by maximum likelihood.

    The scalar must be on a regular grid. Each step uses one batch of about `batch_size`
    points: the pixels nearest to scrambled Sobol points, each at every time. None takes
    512 pixels at every time. The pixels are spread the most evenly when their number,
    `batch_size` over the number of times, is a power of two.
    The velocity sample `reference` is only compared with the estimate in the report, every
    `log_every` steps.
    """
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    n_times, n_y, n_x = scalar.points.grid
    if batch_size is None:
        batch_size = 512 * n_times
    # Every pixel is taken at all times, so this rounds the batch down to whole pixels.
    n_pixels = min(batch_size // n_times, n_y * n_x)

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
                    rows = _sobol_rows(scalar.points.grid, n_pixels, torch.default_generator)
                    rows = rows.to(device)
                    optimizer.zero_grad()
                    loss = gp.loss(TXY[rows], Z[rows])
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                if log_every and (step % log_every == 0 or step == max_steps):
                    print(f"Step {step}")
                    _report_rates(optimizer)
                    _report_gp(gp, scalar)
                    if reference is not None:
                        _report_error(gp.flow, reference, device)
                    print(flush=True)
    finally:
        # Return the model to the CPU even when training is interrupted.
        gp.cpu()


def _sobol_rows(grid, n_pixels, generator):
    """Return the rows, at every time, of the pixels nearest to scrambled Sobol points.

    `n_pixels` Sobol points are drawn over the y-x grid, scrambled with a seed taken from
    `generator`, and each is rounded to a pixel. A pixel that two points share is taken
    once, so a batch can be a little short. `grid` is (n_times, n_y, n_x), with x varying
    fastest.
    """
    n_times, n_y, n_x = grid
    seed = torch.randint(2**31 - 1, (1,), generator=generator).item()
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed)
    # In double precision every point is below 1, so every pixel is on the grid.
    u = engine.draw(n_pixels, dtype=torch.float64)
    pixels = (u[:, 0] * n_y).long() * n_x + (u[:, 1] * n_x).long()
    pixels = torch.unique(pixels)
    first_rows = n_y * n_x * torch.arange(n_times)
    return (first_rows[:, None] + pixels[None, :]).reshape(-1)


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
    print(f"  Variance: {_quantity(gp.variance, squared_units)}")
    print(f"  Noise variance: {_quantity(gp.noise_variance, squared_units)}")
    low, high = gp.lengthscale_range
    length_units = scalar.points.length_units
    if length_units == "m":
        low = low / KM
        high = high / KM
        length_units = "km"
    print(f"  Lengthscale in space: from {low:.4g} to {_quantity(high, length_units)}")
    print(f"  Lengthscale in time: {time}")


def _report_error(flow, reference, device):
    """Print the RMS of the reference and the vector RMSE, overall and at each time."""
    estimate = flow.velocity_sample(reference.points, device=device)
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

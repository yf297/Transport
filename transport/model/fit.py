"""Fit of a transport GP to a scalar sample by maximum likelihood."""

import torch

from ..units import HOUR


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    max_steps=100,
    lr_flow=0.004,
    lr_warp=0.002,
    lr_variance=0.05,
    lr_time_lengthscale=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow, the warp and the covariance of `gp` to a scalar by maximum likelihood.

    The fit takes `max_steps` steps of Adam, numbered from 1.
    Each step uses every point if `batch_size` is None, and otherwise `batch_size` points
    drawn at random over all times and positions.

    There are four learning rates: `lr_flow` for the flow, `lr_warp` for the warp,
    `lr_variance` for the variance and the noise variance together, and
    `lr_time_lengthscale` for the lengthscale of time.
    """
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)

    gp.to(device)
    gp.train()
    variance_parameters = list(gp.covar_module.parameters(recurse=False))
    noise_parameters = list(gp.likelihood.parameters())
    time_parameters = [gp.log_time_lengthscale]
    groups = [
        {"params": gp.flow.parameters(), "name": "flow", "lr": lr_flow},
        {"params": gp.warp.parameters(), "name": "warp", "lr": lr_warp},
        {"params": variance_parameters + noise_parameters, "name": "variance", "lr": lr_variance},
        {"params": time_parameters, "name": "time lengthscale", "lr": lr_time_lengthscale},
    ]
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer,
                                                      total_iters=max_steps,
                                                      power=1)

    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        if batch_size is None:
            loss = gp.loss(TXY, Z)
        else:
            # Drawn on the CPU, so a seed gives the same batches on any device.
            rows = torch.randperm(len(TXY))[:batch_size].to(device)
            loss = gp.loss(TXY[rows], Z[rows])
        loss.backward()
        optimizer.step()
        scheduler.step()

        if log_every and (step % log_every == 0 or step == max_steps):
            print(f"Step {step}")
            _report_rates(optimizer)
            _report_gp(gp, scalar)
            if reference is not None:
                _report_error(gp.flow, reference)
            print(flush=True)

    # The model returns to the CPU, where the results are used.
    gp.cpu()


def _report_rates(optimizer):
    """Print the current learning rate of each group of parameters."""
    rates = []
    for group in optimizer.param_groups:
        rates.append(f"{group['name']} {group['lr']:.2g}")
    print(f"  Learning rates: {', '.join(rates)}")


def _report_gp(gp, scalar):
    """Print the parameters of the GP in the units of the data."""
    squared_units = None
    if scalar.units is not None:
        squared_units = f"({scalar.units})^2"
    print(f"  Variance: {_quantity(gp.variance, squared_units)}")
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    print(f"  Lengthscale in time: {time}")
    print(f"  Noise variance: {_quantity(gp.noise_variance, squared_units)}")


def _report_error(flow, reference):
    """Print the RMS of the reference and the vector RMSE, overall and at each time."""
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

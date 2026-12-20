"""Fits of a transport GP to a scalar sample and of a velocity to a velocity sample."""

import math

import torch

from .gp import exact
from .units import HOUR, KM

# Shares of the steps at which each learning rate ends its warm-up and starts to decay.
_FLOW_WARM_SHARE = 0.1
_FLOW_STOP_SHARE = 0.6
_COVARIANCE_WARM_SHARE = 0.125
_COVARIANCE_STOP_SHARE = 0.8
_NOISE_WARM_SHARE = 0.125
_NOISE_STOP_SHARE = 0.8

# A report with neighbors scores at most this many points, which is enough to compare steps.
_REPORT_POINTS = 1000

# The decay ends at this fraction of the learning rate.
_FINAL_FACTOR = 1 / 15


def _decay(step, stop, max_steps):
    """Return 1 until `stop`, then a cosine decay to `_FINAL_FACTOR` at the last step."""
    if step < stop:
        return 1.0
    progress = min((step - stop) / (max_steps - stop), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return _FINAL_FACTOR + (1 - _FINAL_FACTOR) * cosine


def _ramped_rate(lr, step, max_steps):
    """Return the learning rate of a velocity or flow, which ramps up linearly."""
    warm = _FLOW_WARM_SHARE * max_steps
    if step < warm:
        return lr * step / warm
    return lr * _decay(step, _FLOW_STOP_SHARE * max_steps, max_steps)


def _delayed_rate(lr, step, max_steps, warm_share, stop_share):
    """Return the learning rate of a GP parameter, which is zero during the warm-up."""
    if step < warm_share * max_steps:
        return 0.0
    return lr * _decay(step, stop_share * max_steps, max_steps)


def _set_gp_rates(optimizer, step, max_steps, lr_flow, lr_covariance, lr_noise):
    """Set the learning rates of the flow, the covariance and the noise for `step`."""
    flow_group, covariance_group, noise_group = optimizer.param_groups
    flow_group["lr"] = _ramped_rate(lr_flow, step, max_steps)
    covariance_group["lr"] = _delayed_rate(
        lr_covariance,
        step,
        max_steps,
        _COVARIANCE_WARM_SHARE,
        _COVARIANCE_STOP_SHARE,
    )
    noise_group["lr"] = _delayed_rate(
        lr_noise,
        step,
        max_steps,
        _NOISE_WARM_SHARE,
        _NOISE_STOP_SHARE,
    )


def _report_rates(optimizer):
    """Print the current learning rate of each group of parameters."""
    rates = []
    for group in optimizer.param_groups:
        rates.append(f"{group['name']} {group['lr']:.2g}")
    print(f"  Learning rates: {', '.join(rates)}")


def _quantity(value, units):
    """Return the text for a value with its units, if it has any."""
    if units is None:
        return f"{value:.4g}"
    return f"{value:.4g} {units}"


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


def _report_gp(gp, scalar):
    """Print the parameters of the GP in the units of the data."""
    # Low and high are the 5th and 95th percentiles over the points of the scalar.
    levels = torch.tensor([0.05, 0.5, 0.95])
    lengthscales = gp.lengthscale_sample(scalar.points).values
    low, median, high = torch.quantile(lengthscales, levels).tolist()
    length_units = scalar.points.length_units
    if length_units == "m":
        low = low / KM
        median = median / KM
        high = high / KM
        length_units = "km"
    length = f"low {low:.4g}, median {median:.4g}, high {_quantity(high, length_units)}"
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    deviation = math.sqrt(gp.variance)
    noise_deviation = math.sqrt(gp.noise_variance)
    print(f"  Standard deviation: {_quantity(deviation, scalar.units)}")
    print(f"  Noise standard deviation: {_quantity(noise_deviation, scalar.units)}")
    print(f"  Lengthscale: {length}")
    print(f"  Time lengthscale: {time}")


def _velocity_loss(velocity, TXY, UV):
    """Return the mean squared vector error of the velocity against `UV` at `TXY`."""
    error = velocity.evaluate(TXY) - UV
    return error.square().sum(dim=-1).mean()


def fit_scalar(
    gp,
    scalar,
    reference=None,
    neighbors=None,
    batch_size=None,
    max_steps=100,
    lr_flow=0.004,
    lr_covariance=0.01,
    lr_noise=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow and the covariance of `gp` to a scalar sample by maximum likelihood.

    Each step draws `batch_size` random points, where None takes all of them. The
    velocity sample `reference` is only compared with the estimate in the report, every
    `log_every` steps.

    With `neighbors`, the likelihood is the Vecchia approximation, and every point of a
    batch is predicted from its neighbors among all points. Without them, it is the
    exact likelihood of the batch.
    """
    if neighbors is not None:
        neighbors.check(scalar.points)
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    if batch_size is None:
        batch_size = len(Z)

    gp.to(device)
    gp.train()
    optimizer = torch.optim.Adam(
        [
            {"params": gp.flow.parameters(), "name": "flow"},
            {"params": gp.covar_module.parameters(), "name": "covariance"},
            {"params": gp.likelihood.parameters(), "name": "noise"},
        ]
    )

    try:
        with exact():
            for step in range(max_steps + 1):
                _set_gp_rates(optimizer, step, max_steps, lr_flow, lr_covariance, lr_noise)
                # Step 0 only reports the starting values.
                if step > 0:
                    optimizer.zero_grad()
                    rows = torch.randperm(len(Z), device=device)[:batch_size]
                    loss = gp.loss(TXY, Z, rows, neighbors)
                    loss.backward()
                    optimizer.step()

                if log_every and (step % log_every == 0 or step == max_steps):
                    loss = gp.negative_log_likelihood(
                        scalar,
                        batch_size=batch_size,
                        neighbors=neighbors,
                        max_points=_REPORT_POINTS,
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


def fit_velocity(
    velocity,
    sample,
    batch_size=None,
    max_steps=1000,
    lr=0.004,
    log_every=100,
    device="cpu",
):
    """Fit `velocity` to a velocity sample by least squares.

    Each step draws `batch_size` random points, where None takes all of them. The error
    is reported every `log_every` steps.
    """
    expected = sample.points.velocity_units
    if sample.units != expected:
        raise ValueError(f"The units are {sample.units}, but the points give {expected}.")
    TXY = velocity.scaling.to_model(sample.points).to(device)
    UV = (sample.values / velocity.scaling.speed_scale).to(device)
    if batch_size is None:
        batch_size = len(UV)

    velocity.to(device)
    velocity.train()
    optimizer = torch.optim.Adam([{"params": velocity.parameters(), "name": "velocity"}])

    try:
        for step in range(max_steps + 1):
            for group in optimizer.param_groups:
                group["lr"] = _ramped_rate(lr, step, max_steps)
            # Step 0 only reports the starting values.
            if step > 0:
                optimizer.zero_grad()
                rows = torch.randperm(len(UV), device=device)[:batch_size]
                loss = _velocity_loss(velocity, TXY[rows], UV[rows])
                loss.backward()
                optimizer.step()

            if log_every and (step % log_every == 0 or step == max_steps):
                print(f"Step {step}")
                _report_rates(optimizer)
                _report_error(velocity, sample, device)
                print(flush=True)
    finally:
        # Return the velocity to the CPU even when training is interrupted.
        velocity.cpu()

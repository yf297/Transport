"""Fit of a transport GP to a scalar sample.

The fit takes `max_steps` steps of Adam on random batches of points, and step 0 only
reports the starting values. The learning rate of the flow, and of the warp, rises
linearly over the first 10% of the steps. The learning rates of the covariance and noise
stay at zero for the first 12.5%, so that the flow moves first. Each rate then holds
until it decays along half a cosine to 1/15 of its value at the last step, from 60% of
the steps for the flow and warp and from 80% for the covariance and noise.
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
    max_steps=100,
    lr_flow=0.004,
    lr_covariance=0.01,
    lr_noise=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow, the warp and the covariance of `gp` to a scalar by maximum likelihood.

    The warp, if the GP has one, trains at the learning rate of the flow. Each step draws
    `batch_size` random points, where None takes all of them. The velocity sample
    `reference` is only compared with the estimate in the report, every `log_every` steps.
    """
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    if batch_size is None:
        batch_size = len(Z)

    gp.to(device)
    gp.train()
    groups = [{"params": gp.flow.parameters(), "name": "flow"}]
    if gp.warp is not None:
        groups.append({"params": gp.warp.parameters(), "name": "warp"})
    groups.append({"params": gp.covar_module.parameters(), "name": "covariance"})
    groups.append({"params": gp.likelihood.parameters(), "name": "noise"})
    optimizer = torch.optim.Adam(groups)

    try:
        with exact():
            for step in range(max_steps + 1):
                for group in optimizer.param_groups:
                    if group["name"] == "covariance":
                        group["lr"] = _gp_rate(lr_covariance, step, max_steps)
                    elif group["name"] == "noise":
                        group["lr"] = _gp_rate(lr_noise, step, max_steps)
                    else:
                        # The flow and the warp share a learning rate.
                        group["lr"] = _flow_rate(lr_flow, step, max_steps)
                if step > 0:
                    optimizer.zero_grad()
                    rows = torch.randperm(len(Z), device=device)[:batch_size]
                    loss = gp.loss(TXY[rows], Z[rows])
                    loss.backward()
                    optimizer.step()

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


def _flow_rate(lr, step, max_steps):
    """Return the learning rate of the flow or the warp, which rises over the warm-up."""
    warm = 0.1 * max_steps
    if step < warm:
        return lr * step / warm
    return lr * _decay(step, 0.6 * max_steps, max_steps)


def _gp_rate(lr, step, max_steps):
    """Return the learning rate of a GP parameter, which is zero during the warm-up."""
    if step < 0.125 * max_steps:
        return 0.0
    return lr * _decay(step, 0.8 * max_steps, max_steps)


def _decay(step, start, max_steps):
    """Return 1 until `start`, then half a cosine down to 1/15 at the last step."""
    if step < start:
        return 1.0
    final = 1 / 15
    progress = min((step - start) / (max_steps - start), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return final + (1 - final) * cosine


def _report_rates(optimizer):
    """Print the current learning rate of each group of parameters."""
    rates = []
    for group in optimizer.param_groups:
        rates.append(f"{group['name']} {group['lr']:.2g}")
    print(f"  Learning rates: {', '.join(rates)}")


def _report_gp(gp, scalar):
    """Print the parameters of the GP in the units of the data."""
    length = _quantity(gp.lengthscale, scalar.points.length_units)
    if scalar.points.length_units == "m":
        length = _quantity(gp.lengthscale / KM, "km")
    time = _quantity(gp.time_lengthscale, scalar.points.time_units)
    if scalar.points.time_units == "s":
        time = _quantity(gp.time_lengthscale / HOUR, "hours")
    deviation = math.sqrt(gp.variance)
    noise_deviation = math.sqrt(gp.noise_variance)
    print(f"  Standard deviation: {_quantity(deviation, scalar.units)}")
    print(f"  Noise standard deviation: {_quantity(noise_deviation, scalar.units)}")
    print(f"  Lengthscale: {length}")
    print(f"  Time lengthscale: {time}")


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

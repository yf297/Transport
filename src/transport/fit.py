"""Fits of a transport GP to a scalar sample and of a velocity to a velocity sample."""

import math

import gpytorch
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

# The decay ends at this fraction of the learning rate.
_FINAL_FACTOR = 1 / 15

# The reported loss is the mean over at most this many fixed batches.
_REPORT_BATCHES = 5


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


def _fixed_batches(count, batch_size, device):
    """Return the row batches of the reported loss, the same in every run."""
    generator = torch.Generator()
    generator.manual_seed(0)
    rows = torch.randperm(count, generator=generator).to(device)
    return rows.split(batch_size)[:_REPORT_BATCHES]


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
    print("  time | RMS | RMSE")
    for frame, time in enumerate(reference.points.T.unique().tolist()):
        label = reference.points.time_label(time)
        print(f"  {label} | {speed.frames(frame).rms():.2f} | {error.frames(frame).rms():.2f}")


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


def _gp_loss(gp, mll, TXY, Z):
    """Return the negative log likelihood per point of `Z` at `TXY`."""
    # In training mode GPyTorch only accepts its stored training inputs.
    gp.set_train_data(TXY, Z, strict=False)
    return -mll(gp(TXY), Z)


def _fixed_loss(gp, mll, TXY, Z, batches):
    """Return the mean negative log likelihood per point over fixed batches."""
    total = 0.0
    with torch.no_grad():
        for rows in batches:
            total = total + _gp_loss(gp, mll, TXY[rows], Z[rows]).item()
    return total / len(batches)


def _velocity_loss(velocity, TXY, UV):
    """Return the mean squared vector error of the velocity against `UV` at `TXY`."""
    error = velocity.evaluate(TXY) - UV
    return error.square().sum(dim=-1).mean()


def fit_scalar(
    gp,
    scalar,
    reference=None,
    batch_size=None,
    batches_per_step=1,
    max_steps=100,
    lr_flow=0.004,
    lr_covariance=0.01,
    lr_noise=0.01,
    log_every=5,
    device="cpu",
):
    """Fit the flow and the covariance of `gp` to a scalar sample by maximum likelihood.

    Each step averages the gradient over `batches_per_step` random batches of
    `batch_size` points, where None takes all of them. The velocity sample `reference`
    is only compared with the estimate in the report, every `log_every` steps.
    """
    TXY = gp.flow.scaling.to_model(scalar.points).to(device)
    Z = gp.standardize(scalar.values).to(device)
    if batch_size is None:
        batch_size = len(Z)
    report_batches = _fixed_batches(len(Z), batch_size, device)

    gp.to(device)
    gp.train()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    optimizer = torch.optim.Adam(
        [
            {"params": gp.flow.parameters()},
            {"params": gp.covar_module.parameters()},
            {"params": gp.likelihood.parameters()},
        ]
    )

    try:
        with exact():
            for step in range(max_steps + 1):
                # Step 0 only reports the starting values.
                if step > 0:
                    _set_gp_rates(optimizer, step, max_steps, lr_flow, lr_covariance, lr_noise)
                    optimizer.zero_grad()
                    for batch in range(batches_per_step):
                        rows = torch.randperm(len(Z), device=device)[:batch_size]
                        loss = _gp_loss(gp, mll, TXY[rows], Z[rows]) / batches_per_step
                        loss.backward()
                    optimizer.step()

                if log_every and (step % log_every == 0 or step == max_steps):
                    loss = _fixed_loss(gp, mll, TXY, Z, report_batches)
                    print(f"Step {step}")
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
    optimizer = torch.optim.Adam(velocity.parameters())

    try:
        for step in range(max_steps + 1):
            # Step 0 only reports the starting values.
            if step > 0:
                for group in optimizer.param_groups:
                    group["lr"] = _ramped_rate(lr, step, max_steps)
                optimizer.zero_grad()
                rows = torch.randperm(len(UV), device=device)[:batch_size]
                loss = _velocity_loss(velocity, TXY[rows], UV[rows])
                loss.backward()
                optimizer.step()

            if log_every and (step % log_every == 0 or step == max_steps):
                print(f"Step {step}")
                _report_error(velocity, sample, device)
                print(flush=True)
    finally:
        # Return the velocity to the CPU even when training is interrupted.
        velocity.cpu()

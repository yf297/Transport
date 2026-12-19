"""Gaussian process for a scalar field carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


def exact():
    """Return the setting that makes GPyTorch compute the likelihood exactly."""
    # GPyTorch otherwise switches to approximate solves above 800 points.
    return gpytorch.settings.fast_computations(
        log_prob=False,
        covar_root_decomposition=False,
        solves=False,
    )


class SpaceTimeMatern(gpytorch.kernels.Kernel):
    """Matérn kernel of one distance over rows of (time, x, y).

    The distance divides a difference in time by `time_lengthscale` and a difference in
    position by `lengthscale`. Both are starting values in model units, and
    `lengthscales` holds their current values. `smoothness` is 0.5, 1.5 or 2.5.
    """

    def __init__(self, smoothness, lengthscale, time_lengthscale):
        if smoothness not in (0.5, 1.5, 2.5):
            raise ValueError(f"The smoothness must be 0.5, 1.5 or 2.5, not {smoothness}.")
        super().__init__()
        self.smoothness = smoothness
        # GPyTorch trains a raw value and maps it to a positive one.
        positive = gpytorch.constraints.Positive()
        start = torch.tensor([time_lengthscale, lengthscale])
        raw = nn.Parameter(positive.inverse_transform(start))
        self.register_parameter("raw_lengthscales", raw)
        self.register_constraint("raw_lengthscales", positive)

    @property
    def lengthscales(self):
        """The lengthscale of time and the lengthscale of position, `(2,)`."""
        return self.raw_lengthscales_constraint.transform(self.raw_lengthscales)

    def forward(self, x1, x2, diag=False, **params):
        """Return the covariance between the rows of `x1` and the rows of `x2`."""
        time_scale = self.lengthscales[0]
        position_scale = self.lengthscales[1]
        # x and y share the position lengthscale.
        scales = torch.stack((time_scale, position_scale, position_scale))
        distance = self.covar_dist(x1 / scales, x2 / scales, diag=diag, **params)
        scaled = math.sqrt(2 * self.smoothness) * distance
        if self.smoothness == 0.5:
            polynomial = 1.0
        elif self.smoothness == 1.5:
            polynomial = 1.0 + scaled
        else:
            polynomial = 1.0 + scaled + scaled.square() / 3
        return polynomial * torch.exp(-scaled)


class TransportGP(gpytorch.models.ExactGP):
    """GP whose covariance is one Matérn over the Lagrangian coordinates of its flow.

    The arguments are in the units of the data. `smoothness` is 0.5, 1.5 or 2.5, and it
    and `mean` stay fixed. The others are starting values that the fit trains, and the
    properties of the same names return their current values.
    """

    def __init__(
        self,
        flow,
        smoothness,
        mean,
        variance,
        lengthscale,
        time_lengthscale,
        noise_variance,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.mean = mean
        # The kernel sees the scalar with mean 0 and starting variance 1.
        self.spread = math.sqrt(variance)
        self.mean_module = gpytorch.means.ZeroMean()
        self.matern = SpaceTimeMatern(
            smoothness,
            lengthscale / flow.scaling.length_scale,
            time_lengthscale / flow.scaling.time_scale,
        )
        self.covar_module = gpytorch.kernels.ScaleKernel(self.matern)
        self.covar_module.outputscale = 1.0
        self.likelihood.noise = noise_variance / variance

    @property
    def variance(self):
        """The variance of the scalar, in squared units."""
        return self.covar_module.outputscale.item() * self.spread**2

    @property
    def lengthscale(self):
        """The lengthscale of the positions at time zero, in the units of the points."""
        return self.matern.lengthscales[1].item() * self.flow.scaling.length_scale

    @property
    def time_lengthscale(self):
        """The lengthscale in time, in the time units of the points."""
        return self.matern.lengthscales[0].item() * self.flow.scaling.time_scale

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.spread**2

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.spread

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        inputs = self.flow.evaluate(TXY)
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

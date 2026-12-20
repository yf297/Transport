"""Gaussian process for a scalar field carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


class TransportGP(gpytorch.models.ExactGP):
    """GP whose covariance is one Matérn over the Lagrangian coordinates, warped.

    The flow takes (t, x) to (t, a), where a is the position at time zero, and the warp
    takes a to w(a). The covariance of two points is a Matérn of their distance in
    (t, w(a)), so the warp lets the scale of the scalar change from place to place.
    Without a warp, the Matérn is of the distance in (t, a).

    The other arguments are in the units of the data. `smoothness` is 0.5, 1.5 or 2.5,
    and it and `mean` stay fixed. The others are starting values that the fit trains, and
    the properties of the same names return their current values.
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
        warp=None,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.warp = warp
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
        """The lengthscale of the warped positions, in the length units of the points."""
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
        if self.warp is not None:
            T = inputs[:, :1]
            warped = self.warp.evaluate(inputs[:, 1:])
            inputs = torch.cat((T, warped), dim=-1)
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def loss(self, TXY, Z):
        """Return the negative log likelihood per point of `Z` at `TXY`, in model units."""
        # In training mode GPyTorch only accepts its stored training inputs.
        self.set_train_data(TXY, Z, strict=False)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self)
        return -mll(self(TXY), Z)

    def negative_log_likelihood(self, scalar, batch_size=None, device="cpu"):
        """Return the negative log likelihood per point of a scalar sample.

        None for `batch_size` takes all points at once, which is exact. Otherwise it is
        the mean over at most five random batches, the same ones in every call.
        """
        TXY = self.flow.scaling.to_model(scalar.points).to(device)
        Z = self.standardize(scalar.values).to(device)
        if batch_size is None:
            batch_size = len(Z)
        generator = torch.Generator()
        generator.manual_seed(0)
        rows = torch.randperm(len(Z), generator=generator).to(device)
        batches = rows.split(batch_size)[:5]

        home = self.matern.raw_lengthscales.device
        self.to(device)
        self.train()
        total = 0.0
        try:
            with exact(), torch.no_grad():
                for batch in batches:
                    loss = self.loss(TXY[batch], Z[batch])
                    total = total + loss.item()
        finally:
            # The GP goes back to where it was, even when the computation fails.
            self.to(home)
        return total / len(batches)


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


def exact():
    """Return the setting that makes GPyTorch compute the likelihood exactly."""
    # GPyTorch otherwise switches to approximate solves above 800 points.
    return gpytorch.settings.fast_computations(
        log_prob=False,
        covar_root_decomposition=False,
        solves=False,
    )

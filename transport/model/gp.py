"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


class TransportGP(gpytorch.models.ExactGP):
    """GP of a scalar whose covariance is a Matérn kernel on the flow's output.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves, and the warp takes
    a to phi(a). The covariance is the variance times the kernel at (t, phi(a)), plus
    independent noise at every point.

    The lengthscale of the kernel is 1 in model units, and is not trained.

    The arguments are in the units of the data. `smoothness` (0.5, 1.5 or 2.5) and `mean`
    stay fixed. The others are starting values that the fit trains, and the properties
    return their current values.
    """

    def __init__(
        self,
        flow,
        warp,
        smoothness,
        mean,
        variance,
        time_lengthscale,
        noise_variance,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.warp = warp

        self.mean = mean
        self.sd = math.sqrt(variance)

        start = time_lengthscale / flow.scaling.time_scale.item()
        self.log_time_lengthscale = nn.Parameter(torch.tensor(math.log(start)))

        kernel = gpytorch.kernels.MaternKernel(nu=smoothness)
        kernel.lengthscale = 1.0
        # The warp sets the scale of the labels, so the lengthscale stays fixed.
        kernel.raw_lengthscale.requires_grad_(False)
        self.covar_module = gpytorch.kernels.ScaleKernel(kernel)
        self.covar_module.outputscale = 1.0
        self.likelihood.noise = noise_variance / variance
        self.mean_module = gpytorch.means.ZeroMean()

    @property
    def variance(self):
        """The variance of the scalar, in squared units."""
        return self.covar_module.outputscale.item() * self.sd**2

    @property
    def time_lengthscale(self):
        """The lengthscale of time, in the time units of the points."""
        return self.log_time_lengthscale.exp().item() * self.flow.scaling.time_scale.item()

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.sd**2

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.sd

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        label = self.flow(TXY)
        warped = self.warp(label)
        time = TXY[:, :1] * torch.exp(-self.log_time_lengthscale)
        lagrangian = torch.cat((time, warped), dim=-1)
        mean = self.mean_module(lagrangian)
        # GPyTorch only computes this covariance once the noise is added to it.
        covariance = self.covar_module(lagrangian)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def loss(self, TXY, Z):
        """Return the negative log likelihood per point of `Z (N,)` at `TXY (N, 3)`."""
        prior = self.forward(TXY)
        # The distribution of the observations: the prior with the noise added.
        marginal = self.likelihood.marginal(prior)
        with exact():
            return -marginal.log_prob(Z) / len(Z)


def exact():
    """Return the setting that makes GPyTorch compute the likelihood exactly."""
    # GPyTorch otherwise switches to approximate solves above 800 points.
    return gpytorch.settings.fast_computations(
        log_prob=False,
        covar_root_decomposition=False,
        solves=False,
    )

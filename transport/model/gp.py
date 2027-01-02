"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


class TransportGP(gpytorch.Module):
    """GP of a scalar whose covariance is a Matérn kernel on the flow's output.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves, the warp takes a
    to phi(a), and the scale takes a to s(a). The scalar is s(a) times a process of unit
    scale: a GP whose covariance is the kernel at (t, phi(a)), plus independent noise of
    variance tau^2 at every point. So the standard deviations of the scalar and of its
    noise both vary with s(a), which is constant along a trajectory, and the noise is the
    same fraction of the signal everywhere.

    The arguments are in the units of the data. `smoothness` (0.5, 1.5 or 2.5) and `mean`
    stay fixed. `variance` sets the model units of the scalar, in which the scale starts
    at 1. The others are starting values that the fit trains, and the properties return
    their current values.
    """

    def __init__(
        self,
        flow,
        warp,
        scale,
        smoothness,
        mean,
        variance,
        time_lengthscale,
        space_lengthscale,
        noise_variance,
    ):
        super().__init__()
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.flow = flow
        self.warp = warp
        self.scale = scale

        self.mean = mean
        self.sd = math.sqrt(variance)

        start = time_lengthscale / flow.scaling.time_scale.item()
        self.log_time_lengthscale = nn.Parameter(torch.tensor(math.log(start)))
        start = space_lengthscale / flow.scaling.length_scale.item()
        self.log_space_lengthscale = nn.Parameter(torch.tensor(math.log(start)))

        self.covar_module = gpytorch.kernels.MaternKernel(nu=smoothness)
        self.covar_module.lengthscale = 1.0
        # The lengthscales of time and of space divide the inputs of the kernel, so its own
        # stays fixed at 1.
        self.covar_module.raw_lengthscale.requires_grad_(False)
        self.likelihood.noise = noise_variance / variance
        self.mean_module = gpytorch.means.ZeroMean()

    @property
    def time_lengthscale(self):
        """The lengthscale of time, in the time units of the points."""
        return self.log_time_lengthscale.exp().item() * self.flow.scaling.time_scale.item()

    @property
    def space_lengthscale(self):
        """The lengthscale of space, in the length units of the points."""
        return self.log_space_lengthscale.exp().item() * self.flow.scaling.length_scale.item()

    @property
    def noise_variance(self):
        """The variance of the noise where the scale is 1, in squared units."""
        return self.likelihood.noise.item() * self.sd**2

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.sd

    def log_scale(self, TXY):
        """Return the log of the scale `(N,)` at `TXY (N, 3)` in model units."""
        label = self.flow(TXY)
        return self.scale(label)

    def standard_deviation(self, TXY):
        """Return the standard deviation `(N,)` of the scalar at `TXY (N, 3)`, in its units.

        `TXY` is in model units, as `forward` takes it.
        """
        with torch.no_grad():
            return torch.exp(self.log_scale(TXY)) * self.sd

    def forward(self, TXY):
        """Return the prior distribution of the unit-scale process at `TXY (N, 3)`.

        That is the standardized scalar divided by its scale, without its noise.
        """
        label = self.flow(TXY)
        warped = self.warp(label)
        time = TXY[:, :1] * torch.exp(-self.log_time_lengthscale)
        space = warped * torch.exp(-self.log_space_lengthscale)
        lagrangian = torch.cat((time, space), dim=-1)
        mean = self.mean_module(lagrangian)
        # GPyTorch only computes this covariance once the noise is added to it.
        covariance = self.covar_module(lagrangian)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def loss(self, TXY, Z):
        """Return the negative log likelihood per point of `Z (N,)` at `TXY (N, 3)`.

        The scalar divided by its scale has the distribution of the observations of the
        unit-scale process, so the likelihood is that of the scaled values, less the log
        of the scale at every point, which the change of variables adds.
        """
        prior = self(TXY)
        # The distribution of the observations: the prior with the noise added.
        marginal = self.likelihood.marginal(prior)
        # The flow runs once more here, which is a small part of a step.
        log_scale = self.log_scale(TXY)
        # Exactly, by Cholesky: GPyTorch otherwise switches to conjugate gradients above 800
        # points.
        exact = gpytorch.settings.fast_computations(
            log_prob=False,
            covar_root_decomposition=False,
            solves=False,
        )
        with exact:
            log_prob = marginal.log_prob(Z * torch.exp(-log_scale)) - log_scale.sum()
        return -log_prob / len(Z)

"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


class TransportGP(gpytorch.models.ExactGP):
    """GP of a scalar whose covariance is a `TransportKernel` on the warped output of the flow.

    The flow takes (t, x) to a, the position at time zero, and the warp takes a to w(a).
    The covariance is the variance times the kernel at (t, w(a)), plus independent noise at
    every point.

    The arguments are in the units of the data. `smoothness` (0.5, 1.5 or 2.5) and `mean`
    stay fixed. The others are starting values that the fit trains, and the properties
    return their current values. `lengthscale` is the lengthscale of space.
    """

    def __init__(
        self,
        flow,
        warp,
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
        self.warp = warp
        self.mean = mean
        # The kernel sees the scalar with mean 0 and starting variance 1.
        self.spread = math.sqrt(variance)
        scaling = flow.scaling
        kernel = TransportKernel(
            smoothness,
            lengthscale / scaling.length_scale,
            time_lengthscale / scaling.time_scale,
        )
        self.mean_module = gpytorch.means.ZeroMean()
        # The scale kernel multiplies the kernel by the variance.
        self.covar_module = gpytorch.kernels.ScaleKernel(kernel)
        self.covar_module.outputscale = 1.0
        self.likelihood.noise = noise_variance / variance

    @property
    def variance(self):
        """The variance of the scalar, in squared units."""
        return self.covar_module.outputscale.item() * self.spread**2

    @property
    def lengthscale(self):
        """The lengthscale of space, in the length units of the points."""
        kernel = self.covar_module.base_kernel
        return kernel.log_space_lengthscale.exp().item() * self.flow.scaling.length_scale

    @property
    def time_lengthscale(self):
        """The lengthscale of time, in the time units of the points."""
        kernel = self.covar_module.base_kernel
        return kernel.log_time_lengthscale.exp().item() * self.flow.scaling.time_scale

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.spread**2

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.spread

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        position = self.flow(TXY)
        warped = self.warp(position)
        # The kernel is at (t, w(a)): the time of each point, and its warped position at
        # time zero.
        lagrangian = torch.cat((TXY[:, :1], warped), dim=-1)
        mean = self.mean_module(lagrangian)
        # GPyTorch only computes this covariance once the noise is added to it.
        covariance = self.covar_module(lagrangian)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def loss(self, TXY, Z):
        """Return the negative log likelihood per point of `Z (N,)` at `TXY (N, 3)`."""
        prior = self.forward(TXY)
        # The distribution of the observations: the prior with the noise added.
        marginal = self.likelihood.marginal(prior)
        return -marginal.log_prob(Z) / len(Z)


class TransportKernel(gpytorch.kernels.Kernel):
    """Matérn kernel at points (t, w(a)), with variance 1.

    The squared distance of a pair is its squared time gap over the squared lengthscale of
    time, plus its squared gap in position over the squared lengthscale of space. The
    kernel is the Matérn correlation at that distance.

    `log_space_lengthscale` and `log_time_lengthscale` are the logarithms of the two
    lengthscales, which start at `lengthscale` and `time_lengthscale`. Both are in model
    units.
    """

    def __init__(self, smoothness, lengthscale, time_lengthscale):
        super().__init__()
        self.smoothness = smoothness
        self.log_space_lengthscale = nn.Parameter(torch.tensor(math.log(lengthscale)))
        self.log_time_lengthscale = nn.Parameter(torch.tensor(math.log(time_lengthscale)))

    def forward(self, x1, x2, diag=False, **params):
        """Return the kernel `(N, M)` of the points `x1 (N, 3)` and `x2 (M, 3)`.

        With `diag`, the result `(N,)` is the kernel of each point of `x1` and the same
        point of `x2`.
        """
        if not diag:
            # Every point of `x1` is paired with every point of `x2`.
            x1 = x1[:, None, :]
            x2 = x2[None, :, :]
        gap_t, gap_x, gap_y = (x1 - x2).unbind(dim=-1)
        # A gap is multiplied by exp(-log lengthscale), which is dividing it by the
        # lengthscale. Written this way, the gradient stays finite when the lengthscale of
        # time is infinite.
        scaled_t = gap_t * torch.exp(-self.log_time_lengthscale)
        scaled_x = gap_x * torch.exp(-self.log_space_lengthscale)
        scaled_y = gap_y * torch.exp(-self.log_space_lengthscale)
        squared = scaled_t.square() + scaled_x.square() + scaled_y.square()
        # The floor keeps the gradient of the square root finite on the diagonal.
        distance = squared.clamp_min(1e-12).sqrt()
        return matern(distance, self.smoothness)


def matern(distance, smoothness):
    """Return the Matérn correlation at scaled distances, for smoothness 0.5, 1.5 or 2.5."""
    if smoothness == 0.5:
        return torch.exp(-distance)
    k = math.sqrt(2 * smoothness) * distance
    if smoothness == 1.5:
        return (1 + k) * torch.exp(-k)
    return (1 + k + k.square() / 3) * torch.exp(-k)


def exact():
    """Return the setting that makes GPyTorch compute the likelihood exactly."""
    # GPyTorch otherwise switches to approximate solves above 800 points.
    return gpytorch.settings.fast_computations(
        log_prob=False,
        covar_root_decomposition=False,
        solves=False,
    )

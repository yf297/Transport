"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from torch import nn


class TransportGP(gpytorch.models.ExactGP):
    """GP of a scalar whose covariance is a Matérn kernel on the flow's output.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves, and the warp takes
    a to phi(a). The covariance is the variance times the kernel at (t, phi(a)), plus
    independent noise at every point. With no warp (None), the kernel is at (t, a).

    The lengthscale matrix of space is T T^T, with T lower triangular: the lengthscales
    of x and y on its diagonal, and the shear times that of x below it. It starts
    isotropic at `space_lengthscale`, and is trained only without a warp, which stretches
    the labels instead.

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
        space_lengthscale,
        noise_variance,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.warp = warp

        self.mean = mean
        self.sd = math.sqrt(variance)

        start = time_lengthscale / flow.scaling.time_scale
        self.log_time_lengthscale = nn.Parameter(torch.tensor(math.log(start)))

        start = space_lengthscale / flow.scaling.length_scale
        self.log_space_lengthscales = nn.Parameter(torch.full((2,), math.log(start)))
        self.shear = nn.Parameter(torch.zeros(()))
        self.log_space_lengthscales.requires_grad_(warp is None)
        self.shear.requires_grad_(warp is None)

        # Time and space are scaled before the kernel, whose own lengthscale stays 1.
        kernel = gpytorch.kernels.MaternKernel(nu=smoothness)
        kernel.lengthscale = 1.0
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
        return self.log_time_lengthscale.exp().item() * self.flow.scaling.time_scale

    @property
    def space_lengthscales(self):
        """The lengthscales along the long and the short axis of the lengthscale matrix.

        They are in the length units of the points.
        """
        lengthscales, angle = self._space_axes()
        return lengthscales[1], lengthscales[0]

    @property
    def space_angle(self):
        """The angle of the long axis of the lengthscale matrix, in degrees from the x axis."""
        lengthscales, angle = self._space_axes()
        return angle

    def _space_axes(self):
        """Return the lengthscales along the axes of T T^T, short first, and the long's angle."""
        l_x, l_y = self.log_space_lengthscales.exp().tolist()
        shear = self.shear.item()
        T = torch.tensor([[l_x, 0.0], [shear * l_x, l_y]])
        # The eigenvalues come in ascending order.
        values, vectors = torch.linalg.eigh(T @ T.T)
        lengthscales = values.sqrt() * self.flow.scaling.length_scale
        # An axis has no direction, so the angle is from 0 to 180 degrees.
        angle = math.degrees(math.atan2(vectors[1, 1].item(), vectors[0, 1].item())) % 180
        return lengthscales.tolist(), angle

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
        if self.warp is not None:
            label = self.warp(label)
        time = TXY[:, :1] * torch.exp(-self.log_time_lengthscale)
        # The label divided by T: the shear times x is taken from y, then each is divided
        # by its lengthscale.
        x = label[:, :1]
        y = label[:, 1:] - self.shear * x
        space = torch.cat((x, y), dim=-1) * torch.exp(-self.log_space_lengthscales)
        lagrangian = torch.cat((time, space), dim=-1)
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

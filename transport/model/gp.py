"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from linear_operator.operators import DenseLinearOperator
from torch import nn

# The smoothness of the rough component.
_ROUGH_SMOOTHNESS = 0.5


class TransportGP(gpytorch.Module):
    """GP of a scalar carried by a flow, with a smooth and a rough component.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves, the warp takes a
    to phi(a), the scale takes a to s(a) and the ratio takes a to r(a). The scalar is

        s(a) (f + r(a) g + noise),

    where f is a GP whose covariance is a Matérn kernel of `smoothness` at (t, phi(a)), g
    is an independent GP whose covariance is a Matérn kernel of smoothness 1/2 at (t, a),
    the rough component, and the noise is independent at every point, with variance
    tau^2. So the standard deviations of the scalar and of its noise both vary with s(a),
    the noise is the same fraction of the smooth signal everywhere, and the rough signal
    is r(a) of it. Both vary along a, so they are constant along a trajectory.

    The kernel of f has lengthscale 1 in model units, which the warp sets. The kernel of g
    has lengthscale `rough_lengthscale` in space and `rough_time_lengthscale` in time, and
    that of f has `time_lengthscale` in time; the three are trained.

    The arguments are in the units of the data. `smoothness` (0.5, 1.5 or 2.5) and `mean`
    stay fixed. `variance` sets the model units of the scalar, in which the scale starts
    at 1, and the ratio starts at the square root of `rough_fraction`. The others are
    starting values that the fit trains, and the properties return their current values.
    """

    def __init__(
        self,
        flow,
        warp,
        scale,
        ratio,
        smoothness,
        mean,
        variance,
        time_lengthscale,
        rough_fraction,
        rough_lengthscale,
        rough_time_lengthscale,
        noise_variance,
    ):
        super().__init__()
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.flow = flow
        self.warp = warp
        self.scale = scale
        self.ratio = ratio

        self.mean = mean
        self.sd = math.sqrt(variance)
        self.log_ratio_start = 0.5 * math.log(rough_fraction)

        time_scale = flow.scaling.time_scale.item()
        length_scale = flow.scaling.length_scale.item()
        start = math.log(time_lengthscale / time_scale)
        self.log_time_lengthscale = nn.Parameter(torch.tensor(start))
        start = math.log(rough_lengthscale / length_scale)
        self.log_rough_lengthscale = nn.Parameter(torch.tensor(start))
        start = math.log(rough_time_lengthscale / time_scale)
        self.log_rough_time_lengthscale = nn.Parameter(torch.tensor(start))

        # The kernels have lengthscale 1: the warp and the lengthscales above scale the
        # coordinates they see.
        self.covar_module = gpytorch.kernels.MaternKernel(nu=smoothness)
        self.covar_module.lengthscale = 1.0
        self.covar_module.raw_lengthscale.requires_grad_(False)
        self.rough_module = gpytorch.kernels.MaternKernel(nu=_ROUGH_SMOOTHNESS)
        self.rough_module.lengthscale = 1.0
        self.rough_module.raw_lengthscale.requires_grad_(False)
        self.likelihood.noise = noise_variance / variance
        self.mean_module = gpytorch.means.ZeroMean()

    @property
    def time_lengthscale(self):
        """The lengthscale of time, in the time units of the points."""
        return self.log_time_lengthscale.exp().item() * self.flow.scaling.time_scale.item()

    @property
    def rough_lengthscale(self):
        """The lengthscale of the rough component in space, in the length units of the points."""
        return self.log_rough_lengthscale.exp().item() * self.flow.scaling.length_scale.item()

    @property
    def rough_time_lengthscale(self):
        """The lengthscale of the rough component in time, in the time units of the points."""
        return self.log_rough_time_lengthscale.exp().item() * self.flow.scaling.time_scale.item()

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

    def log_ratio(self, label):
        """Return the log of the ratio `(N,)` of the rough signal to the smooth, at labels."""
        return self.log_ratio_start + self.ratio(label)

    def rough_ratio(self, TXY):
        """Return the ratio `(N,)` of the rough signal to the smooth at `TXY (N, 3)`.

        `TXY` is in model units, as `forward` takes it.
        """
        with torch.no_grad():
            label = self.flow(TXY)
            return torch.exp(self.log_ratio(label))

    def forward(self, TXY):
        """Return the prior distribution of the unit-scale process at `TXY (N, 3)`.

        That is the standardized scalar divided by its scale, without its noise: the smooth
        component plus the ratio times the rough one.
        """
        label = self.flow(TXY)
        warped = self.warp(label)
        time = TXY[:, :1] * torch.exp(-self.log_time_lengthscale)
        lagrangian = torch.cat((time, warped), dim=-1)
        rough_time = TXY[:, :1] * torch.exp(-self.log_rough_time_lengthscale)
        rough_label = label * torch.exp(-self.log_rough_lengthscale)
        rough_lagrangian = torch.cat((rough_time, rough_label), dim=-1)
        ratio = torch.exp(self.log_ratio(label))
        mean = self.mean_module(lagrangian)
        # The smooth covariance stays lazy, so GPyTorch computes it once the noise is added.
        # The rough one is formed, to be scaled by the ratio at each of the two points, and
        # wrapped so that the sum stays lazy.
        covariance = self.covar_module(lagrangian)
        rough = self.rough_module(rough_lagrangian).to_dense()
        rough = DenseLinearOperator(ratio[:, None] * rough * ratio[None, :])
        return gpytorch.distributions.MultivariateNormal(mean, covariance + rough)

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

"""Gaussian process for a scalar carried by a flow."""

import math

import gpytorch
import torch
from torch import nn

from ..units import HOUR

# The lengthscale of time stays above this, for data with times in seconds.
MIN_TIME_LENGTHSCALE = 2 * HOUR


class TransportGP(gpytorch.models.ExactGP):
    """GP of a scalar whose covariance is a `TransportKernel` on the flow's output.

    The flow takes (t, x) to (t, a), where a is the position at time zero. The covariance
    is the variance times the kernel at (t, a), plus independent noise at every point.

    The arguments are in the units of the data. `smoothness` (0.5, 1.5 or 2.5) and `mean`
    stay fixed. The others are starting values that the fit trains, and the properties
    return their current values. `lengthscale` is the starting lengthscale of space, the
    same everywhere, and its matrix has `lengthscale_per_side` centers along each side.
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
        lengthscale_per_side=4,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.mean = mean
        # The kernel sees the scalar with mean 0 and starting variance 1.
        self.spread = math.sqrt(variance)
        scaling = flow.scaling
        # Synthetic data has no hours, so there the lengthscale of time is only positive.
        min_time_lengthscale = 0.0
        if scaling.time_units == "s":
            min_time_lengthscale = MIN_TIME_LENGTHSCALE / scaling.time_scale
        kernel = TransportKernel(
            scaling,
            smoothness,
            lengthscale / scaling.length_scale,
            min_time_lengthscale,
            lengthscale_per_side,
        )
        kernel.lengthscale = time_lengthscale / scaling.time_scale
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
    def lengthscale_range(self):
        """The smallest and largest lengthscale of space, in the length units of the points."""
        low, high = self.covar_module.base_kernel.lengthscale_matrix.range()
        length_scale = self.flow.scaling.length_scale
        return low * length_scale, high * length_scale

    @property
    def time_lengthscale(self):
        """The lengthscale of time, in the time units of the points."""
        return self.covar_module.base_kernel.lengthscale.item() * self.flow.scaling.time_scale

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.spread**2

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.spread

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        lagrangian = self.flow.evaluate(TXY)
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
    """Nonstationary Matérn of Paciorek and Schervish (2006) at points (t, a), with variance 1.

    Each position a has a lengthscale matrix L(a), and a pair of points uses the mean M of
    its two matrices. The squared distance of a pair is its squared time gap over l0^2 plus
    (a - b)^T M^-1 (a - b). The kernel is the Matérn correlation at that distance times
    |L(a)|^(1/4) |L(b)|^(1/4) / |M|^(1/2), which is 1 when the two matrices agree.

    GPyTorch's `lengthscale` of this kernel is l0, the lengthscale of time, which stays
    above `min_time_lengthscale`. `lengthscale_matrix` is the `LengthscaleMatrix` of space,
    which starts at `lengthscale`^2 times the identity. All are in model units.
    """

    has_lengthscale = True

    def __init__(
        self,
        scaling,
        smoothness,
        lengthscale,
        min_time_lengthscale,
        lengthscale_per_side,
    ):
        constraint = gpytorch.constraints.GreaterThan(min_time_lengthscale)
        super().__init__(lengthscale_constraint=constraint)
        self.smoothness = smoothness
        self.lengthscale_matrix = LengthscaleMatrix(scaling, lengthscale, lengthscale_per_side)

    def forward(self, x1, x2, diag=False, **params):
        """Return the kernel `(N, M)` of the points `x1 (N, 3)` and `x2 (M, 3)`.

        With `diag`, the result `(N,)` is the kernel of each point of `x1` and the same
        point of `x2`.
        """
        matrix1 = self.lengthscale_matrix(x1[:, 1:])
        matrix2 = self.lengthscale_matrix(x2[:, 1:])
        if not diag:
            # Every point of `x1` is paired with every point of `x2`.
            x1 = x1[:, None, :]
            x2 = x2[None, :, :]
            matrix1 = matrix1[:, None, :]
            matrix2 = matrix2[None, :, :]
        mean = (matrix1 + matrix2) / 2
        xx, xy, yy = mean.unbind(dim=-1)
        gap_t, gap_x, gap_y = (x1 - x2).unbind(dim=-1)
        time_gap = (gap_t / self.lengthscale[0, 0]).square()
        # (a - b)^T M^-1 (a - b), with the inverse of the 2 x 2 matrix written out.
        position_gap = yy * gap_x.square() - 2 * xy * gap_x * gap_y + xx * gap_y.square()
        position_gap = position_gap / _determinant(mean)
        # The floor keeps the gradient of the square root finite on the diagonal.
        distance = (time_gap + position_gap).clamp_min(1e-12).sqrt()
        agreement = (_determinant(matrix1) * _determinant(matrix2)).pow(0.25)
        agreement = agreement / _determinant(mean).sqrt()
        return agreement * matern(distance, self.smoothness)


class LengthscaleMatrix(nn.Module):
    """A positive definite 2 x 2 matrix that varies smoothly with the position at time zero.

    The region of the scaling is cut into `per_side` x `per_side` equal cells, with a
    center in the middle of each. The matrix at a position is a weighted average of the
    T_i T_i^T of the centers, where T_i is lower triangular. The weights are Gaussian
    bumps, exp(-distance^2 / width^2), scaled to add up to 1, where `width` is half the
    longer side of a cell.

    `coef (K, 3)` holds for each center the logarithm of the first diagonal entry of T_i,
    its entry below the diagonal and the logarithm of its second diagonal entry. Every T_i
    starts at `lengthscale` times the identity. A symmetric matrix is kept as its three
    entries (xx, xy, yy). Positions are in model units.
    """

    def __init__(self, scaling, lengthscale, per_side):
        super().__init__()
        widths = scaling.sides / per_side
        steps = torch.arange(per_side) + 0.5
        # The middle of the region is the origin.
        x = widths[0] * steps - scaling.sides[0] / 2
        y = widths[1] * steps - scaling.sides[1] / 2
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("centers", torch.stack((grid_x, grid_y), dim=-1).flatten(0, 1))
        self.width = widths.max().item() / 2
        coef = torch.zeros(per_side**2, 3)
        coef[:, 0] = math.log(lengthscale)
        coef[:, 2] = math.log(lengthscale)
        self.coef = nn.Parameter(coef)

    def forward(self, positions):
        """Return the matrices `(N, 3)` at `positions (N, 2)`."""
        first = self.coef[:, 0].exp()
        below = self.coef[:, 1]
        second = self.coef[:, 2].exp()
        # T T^T for T = [[first, 0], [below, second]].
        xx = first.square()
        xy = first * below
        yy = below.square() + second.square()
        at_centers = torch.stack((xx, xy, yy), dim=-1)
        # The square root in `torch.cdist` has no finite gradient at a center.
        squared = (positions[:, None, :] - self.centers[None, :, :]).square().sum(dim=-1)
        weights = torch.softmax(-squared / self.width**2, dim=1)
        return weights @ at_centers

    def range(self):
        """Return the smallest and largest lengthscale at the centers, over all directions.

        The lengthscales of a matrix are the square roots of its two eigenvalues.
        """
        xx, xy, yy = self.forward(self.centers).unbind(dim=-1)
        # The eigenvalues of a symmetric 2 x 2 matrix are `middle` - and + `radius`.
        middle = (xx + yy) / 2
        radius = (((xx - yy) / 2).square() + xy.square()).sqrt()
        smallest = (middle - radius).min().sqrt()
        largest = (middle + radius).max().sqrt()
        return smallest.item(), largest.item()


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


def _determinant(matrix):
    """Return the determinants of symmetric 2 x 2 matrices kept as `(..., 3)`."""
    xx, xy, yy = matrix.unbind(dim=-1)
    return xx * yy - xy.square()

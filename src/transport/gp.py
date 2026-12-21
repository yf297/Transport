"""Gaussian process for a scalar field carried by a flow."""

import math

import gpytorch
import torch
from linear_operator import to_linear_operator

from .samples import ScalarSample
from .units import HOUR, KM

# The scalar may not forget faster than this. It applies to data with times in seconds.
_MIN_TIME_LENGTHSCALE = 2 * HOUR


class TransportGP(gpytorch.models.ExactGP):
    """GP with a Matérn covariance over the Lagrangian coordinates.

    The flow takes (t, x) to (t, a), where a is the position at time zero. The covariance
    of two points is a Matérn of their distance in (t, a), with one lengthscale for time and
    one for space.

    The size of the variations and the lengthscale of space change from place to place.
    Each is multiplied by its own `SpatialFactor` of a, the amplitude and the lengthscale
    factor. The first has `amplitude_per_side` x `amplitude_per_side` centers over the
    region of the scaling, and the second `lengthscale_per_side` x `lengthscale_per_side`.
    With 1 per side, a factor is 1 everywhere.

    The other arguments are in the units of the data. `smoothness` is 0.5, 1.5 or 2.5, and
    it and `mean` stay fixed. The others are starting values that the fit trains, and the
    properties below return their current values. The time lengthscale cannot go below
    `_MIN_TIME_LENGTHSCALE`.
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
        amplitude_per_side=4,
        lengthscale_per_side=4,
    ):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.mean = mean
        # The kernel sees the scalar with mean 0 and starting variance 1.
        self.spread = math.sqrt(variance)
        # Synthetic data has no hours, so there the time lengthscale only has to be positive.
        min_time = 0.0
        if flow.scaling.time_units == "s":
            min_time = _MIN_TIME_LENGTHSCALE / flow.scaling.time_scale
        time_start = time_lengthscale / flow.scaling.time_scale
        position_start = lengthscale / flow.scaling.length_scale
        if time_start <= min_time:
            raise ValueError("The time lengthscale starts at or below the smallest one allowed.")
        # This kernel only holds the lengthscales of time and space, in this order, and
        # `_covariance` computes with them.
        smallest = torch.tensor([min_time, 0.0])
        self.matern = gpytorch.kernels.MaternKernel(
            nu=smoothness,
            ard_num_dims=2,
            lengthscale_constraint=gpytorch.constraints.GreaterThan(smallest),
        )
        self.matern.lengthscale = torch.tensor([time_start, position_start])
        self.covar_module = gpytorch.kernels.ScaleKernel(self.matern)
        self.covar_module.outputscale = 1.0
        # Stored here, their parameters belong to the covariance, and the fit trains them so.
        self.covar_module.amplitude = SpatialFactor(flow.scaling, amplitude_per_side)
        self.covar_module.lengthscale_factor = SpatialFactor(flow.scaling, lengthscale_per_side)
        self.likelihood.noise = noise_variance / variance

    @property
    def variance(self):
        """The variance of the scalar where the amplitude is 1, in squared units."""
        return self.covar_module.outputscale.item() * self.spread**2

    @property
    def amplitude_range(self):
        """The smallest and largest amplitude at its centers."""
        return self.covar_module.amplitude.range()

    @property
    def lengthscale_range(self):
        """The smallest and largest lengthscale at its centers, in the units of the points."""
        lengthscale = self.matern.lengthscale[0, 1].item() * self.flow.scaling.length_scale
        low, high = self.covar_module.lengthscale_factor.range()
        return lengthscale * low, lengthscale * high

    @property
    def time_lengthscale(self):
        """The lengthscale in time, in the time units of the points."""
        return self.matern.lengthscale[0, 0].item() * self.flow.scaling.time_scale

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.spread**2

    def lengthscale_sample(self, points):
        """Return the lengthscale at `points` as a scalar sample, in km if they are in meters.
        """
        device = self.likelihood.noise.device
        TXY = self.flow.scaling.to_model(points).to(device)
        with torch.no_grad():
            A = self.flow.evaluate(TXY)[:, 1:]
            factor = self.covar_module.lengthscale_factor(A)
            lengthscale = (self.matern.lengthscale[0, 1] * factor).cpu()
        values = self.flow.scaling.length_scale * lengthscale
        if points.length_units == "m":
            return ScalarSample(points, values / KM, "km")
        return ScalarSample(points, values, points.length_units)

    def amplitude_sample(self, points):
        """Return the amplitude at `points` as a scalar sample, which has no units."""
        device = self.likelihood.noise.device
        TXY = self.flow.scaling.to_model(points).to(device)
        with torch.no_grad():
            A = self.flow.evaluate(TXY)[:, 1:]
            values = self.covar_module.amplitude(A).cpu()
        return ScalarSample(points, values, None)

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.spread

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        lagrangian = self.flow.evaluate(TXY)
        mean = torch.zeros_like(lagrangian[:, 0])
        # Given a plain matrix, GPyTorch factors it at once, before the noise is added, and
        # that fails when the matrix is nearly singular.
        covariance = to_linear_operator(self._covariance(lagrangian))
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def _covariance(self, lagrangian):
        """Return the covariance `(N, N)` of the points at `lagrangian (N, 3)`, without noise.

        The lengthscales vary as in Paciorek and Schervish (2006).
        """
        T = lagrangian[:, 0] / self.matern.lengthscale[0, 0]
        A = lagrangian[:, 1:]
        amplitude = self.covar_module.amplitude(A)
        lengthscale = self.matern.lengthscale[0, 1] * self.covar_module.lengthscale_factor(A)
        # A pair of points uses the mean of its two squared lengthscales.
        pair = (lengthscale[:, None].square() + lengthscale[None, :].square()) / 2
        time_gap = (T[:, None] - T[None, :]).square()
        position_gap = (A[:, None, :] - A[None, :, :]).square().sum(-1)
        squared = time_gap + position_gap / pair
        # The floor keeps the gradient of the square root finite on the diagonal.
        distance = squared.clamp_min(1e-12).sqrt()
        # This is 1 when the two lengthscales agree and smaller when they differ.
        agreement = lengthscale[:, None] * lengthscale[None, :] / pair
        variance = self.covar_module.outputscale * amplitude[:, None] * amplitude[None, :]
        return variance * agreement * _matern(distance, self.matern.nu)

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

        home = self.likelihood.noise.device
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


class SpatialFactor(torch.nn.Module):
    """A positive factor that varies smoothly with the position at time zero.

    The region of the scaling is cut into `per_side` x `per_side` equal cells, with a fixed
    center in the middle of each. The logarithm of the factor is a weighted average of the
    coefficients `coef (K,)`, one for each center, minus their mean. The weights are
    Gaussian bumps around the centers, as wide as the longer side of a cell and scaled to
    add up to 1.

    The coefficients start at zero, where the factor is 1 everywhere, and only they are
    trained. A single center always gives 1. Positions are in model units.
    """

    def __init__(self, scaling, per_side):
        super().__init__()
        widths = scaling.sides / per_side
        steps = torch.arange(per_side) + 0.5
        # The middle of the region is the origin.
        x = widths[0] * steps - scaling.sides[0] / 2
        y = widths[1] * steps - scaling.sides[1] / 2
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("centers", torch.stack((grid_x, grid_y), dim=-1).flatten(0, 1))
        self.spacing = widths.max().item()
        self.coef = torch.nn.Parameter(torch.zeros(per_side**2))

    def forward(self, A):
        """Return the factor `(N,)` at the positions `A (N, 2)`."""
        # The square root in `torch.cdist` has no finite gradient at a center.
        squared = (A[:, None, :] - self.centers[None]).square().sum(-1)
        weights = torch.softmax(-squared / (2 * self.spacing**2), dim=1)
        return torch.exp(weights @ self.coef - self.coef.mean())

    def range(self):
        """Return the smallest and largest factor at the centers."""
        values = self(self.centers)
        return values.min().item(), values.max().item()


def _matern(distance, smoothness):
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

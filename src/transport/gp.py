"""Gaussian process for a scalar field carried by a flow."""

import math

import gpytorch
import torch
from torch import nn

from .samples import ScalarSample

# A likelihood in batches is the mean over at most this many of them.
_MAX_BATCHES = 5
# The width of the hidden layer of the lengthscale network.
_LENGTHSCALE_HIDDEN = 16


def exact():
    """Return the setting that makes GPyTorch compute the likelihood exactly."""
    # GPyTorch otherwise switches to approximate solves above 800 points.
    return gpytorch.settings.fast_computations(
        log_prob=False,
        covar_root_decomposition=False,
        solves=False,
    )


class SpaceTimeMatern(gpytorch.kernels.Kernel):
    """Matérn kernel over rows of (time, x, y), with a lengthscale that varies with position.

    Every row has its own position lengthscale, which is `lengthscale` times the
    exponential of a small network of (x, y). A pair of rows uses the root mean square
    of its two lengthscales, and a factor lowers its covariance when the two differ, as
    in Paciorek and Schervish (2006). Time has the single `time_lengthscale`. Both
    arguments are starting values in model units, and `lengthscales` holds their current
    values. `smoothness` is 0.5, 1.5 or 2.5.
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
        # The base lengthscale sets the overall level, so the output needs no bias.
        output = nn.Linear(_LENGTHSCALE_HIDDEN, 1, bias=False)
        # A zero output keeps the position lengthscale at its starting value everywhere.
        nn.init.zeros_(output.weight)
        self.net = nn.Sequential(nn.Linear(2, _LENGTHSCALE_HIDDEN), nn.Tanh(), output)

    @property
    def lengthscales(self):
        """The lengthscale of time and the base lengthscale of position, `(2,)`."""
        return self.raw_lengthscales_constraint.transform(self.raw_lengthscales)

    def position_lengthscale(self, XY):
        """Return the position lengthscale `(N,)` at positions `XY (N, 2)`."""
        factor = torch.exp(self.net(XY)[..., 0])
        return self.lengthscales[1] * factor

    def forward(self, x1, x2, diag=False, **params):
        """Return the covariance between the rows of `x1` and the rows of `x2`."""
        T1 = x1[..., 0]
        T2 = x2[..., 0]
        XY1 = x1[..., 1:]
        XY2 = x2[..., 1:]
        scale1 = self.position_lengthscale(XY1)
        scale2 = self.position_lengthscale(XY2)
        if not diag:
            # Every row of `x1` meets every row of `x2`.
            T1 = T1[..., :, None]
            T2 = T2[..., None, :]
            scale1 = scale1[..., :, None]
            scale2 = scale2[..., None, :]
        # A pair of rows uses the mean of its two squared lengthscales.
        pair = (scale1.square() + scale2.square()) / 2
        time_gap = (T1 - T2) / self.lengthscales[0]
        position_gap = self.covar_dist(XY1, XY2, diag=diag, square_dist=True, **params)
        squared = time_gap.square() + position_gap / pair
        # The floor keeps the gradient of the square root finite where the distance is zero.
        distance = squared.clamp_min(1e-30).sqrt()
        scaled = math.sqrt(2 * self.smoothness) * distance
        if self.smoothness == 0.5:
            polynomial = 1.0
        elif self.smoothness == 1.5:
            polynomial = 1.0 + scaled
        else:
            polynomial = 1.0 + scaled + scaled.square() / 3
        # This factor is 1 when the two lengthscales agree and smaller when they differ.
        agreement = scale1 * scale2 / pair
        return agreement * polynomial * torch.exp(-scaled)


class TransportGP(gpytorch.models.ExactGP):
    """GP whose covariance is one Matérn over the Lagrangian coordinates of its flow.

    The arguments are in the units of the data. `smoothness` is 0.5, 1.5 or 2.5, and it
    and `mean` stay fixed. The others are starting values that the fit trains, and the
    properties of the same names return their current values.

    The lengthscale starts at `lengthscale` everywhere. The fit trains a small network
    that lets it vary with the position at time zero, and `lengthscale_sample` returns it.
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
    def time_lengthscale(self):
        """The lengthscale in time, in the time units of the points."""
        return self.matern.lengthscales[0].item() * self.flow.scaling.time_scale

    @property
    def noise_variance(self):
        """The variance of the noise, in squared units."""
        return self.likelihood.noise.item() * self.spread**2

    def lengthscale_sample(self, points):
        """Return the lengthscale at `points` as a scalar sample in their length units."""
        device = self.matern.raw_lengthscales.device
        TXY = self.flow.scaling.to_model(points).to(device)
        with torch.no_grad():
            # The lengthscale belongs to the parcel, so it is read at the position at time zero.
            lagrangian = self.flow.evaluate(TXY)
            lengthscale = self.matern.position_lengthscale(lagrangian[:, 1:])
        values = self.flow.scaling.length_scale * lengthscale.cpu()
        return ScalarSample(points, values, points.length_units)

    def standardize(self, values):
        """Return scalar `values (N,)` in model units."""
        return (values - self.mean) / self.spread

    def forward(self, TXY):
        """Return the prior distribution of the standardized scalar at `TXY (N, 3)`."""
        inputs = self.flow.evaluate(TXY)
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)

    def loss(self, TXY, Z, rows, neighbors):
        """Return the negative log likelihood per point of the points `rows`.

        `TXY` and `Z` hold every point in model units. The likelihood is exact when
        `neighbors` is None, and the Vecchia approximation otherwise.
        """
        if neighbors is None:
            return self._exact_loss(TXY[rows], Z[rows])
        return self._vecchia_loss(TXY, Z, rows, neighbors)

    def _exact_loss(self, TXY, Z):
        """Return the exact negative log likelihood per point of `Z` at `TXY`."""
        # In training mode GPyTorch only accepts its stored training inputs.
        self.set_train_data(TXY, Z, strict=False)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self)
        return -mll(self(TXY), Z)

    def _vecchia_loss(self, TXY, Z, rows, neighbors):
        """Return the Vecchia negative log likelihood per point, averaged over `rows`.

        Each of those points is predicted from its neighbors among `TXY` and `Z`, which
        hold every point in model units.
        """
        # The tables stay on the CPU, and only the lines of this batch are moved.
        present = neighbors.present[rows.cpu()].to(TXY.device)
        neighbor_rows = neighbors.rows[rows.cpu()].to(TXY.device)
        # Each point comes last in its own group, after its neighbors.
        group = torch.cat((neighbor_rows, rows[:, None]), dim=1)
        present = torch.cat((present, torch.ones_like(present[:, :1])), dim=1)

        # The flow is computed once for each point that appears in any group.
        needed, places = torch.unique(group, return_inverse=True)
        inputs = self.flow.evaluate(TXY[needed])[places]
        covariance = self.covar_module(inputs).to_dense()
        # Padding becomes independent values of 0 with variance 1, which changes nothing.
        covariance = covariance * (present[:, :, None] & present[:, None, :])
        diagonal = torch.where(present, self.likelihood.noise, 1.0)
        factor = torch.linalg.cholesky(covariance + torch.diag_embed(diagonal))
        values = torch.where(present, Z[group], 0.0)
        whitened = torch.linalg.solve_triangular(factor, values[:, :, None], upper=False)

        # The last entries hold each point's error and deviation given its neighbors.
        error = whitened[:, -1, 0]
        deviation = factor[:, -1, -1]
        losses = 0.5 * error.square() + deviation.log() + 0.5 * math.log(2 * math.pi)
        return losses.mean()

    def negative_log_likelihood(
        self,
        scalar,
        batch_size=None,
        neighbors=None,
        max_points=None,
        device="cpu",
    ):
        """Return the negative log likelihood per point of a scalar sample.

        None for `batch_size` takes all points at once, which is exact. Otherwise it is
        the mean over a few random batches, the same ones in every call.

        With `neighbors` it is the Vecchia approximation over all points instead, and
        `batch_size` only sets how many are computed at once. `max_points` then limits it
        to that many random points, the same ones in every call.
        """
        TXY = self.flow.scaling.to_model(scalar.points).to(device)
        Z = self.standardize(scalar.values).to(device)
        if batch_size is None:
            batch_size = len(Z)
        generator = torch.Generator()
        generator.manual_seed(0)
        rows = torch.randperm(len(Z), generator=generator).to(device)
        if neighbors is None:
            batches = rows.split(batch_size)[:_MAX_BATCHES]
        else:
            neighbors.check(scalar.points)
            batches = rows[:max_points].split(batch_size)

        home = self.matern.raw_lengthscales.device
        self.to(device)
        self.train()
        total = 0.0
        count = 0
        try:
            with exact(), torch.no_grad():
                for batch in batches:
                    loss = self.loss(TXY, Z, batch, neighbors)
                    total = total + len(batch) * loss.item()
                    count = count + len(batch)
        finally:
            # The GP goes back to where it was, even when the computation fails.
            self.to(home)
        return total / count

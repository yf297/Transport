"""Space-time drift model of Sahoo, Guinness and Reich (2022), a baseline for the transport GP."""

import math

import gpytorch
import torch
from torch import nn

from ..model.gp import exact
from ..samples import VelocitySample
from ..scaling import Scaling


class Drift:
    """Estimate one constant velocity per window of a scalar on a regular grid.

    A window is a square of grid points at 3 consecutive times. There the scalar is a
    pattern carried at one velocity u, Z(t, x) = W(t, x - t u), with a Matérn covariance
    for W (`DriftGP`). Every window gets its own u by maximum likelihood, at its center,
    and the estimates of each time are smoothed with a Gaussian kernel that weights each
    window by the inverse of the variance of its u.

    `window_length` and `stride`, the distance between centers, are in the length units of
    the points and are rounded to whole grid steps. `smoothness` is 0.5, 1.5 or 2.5.

    After `fit`, `velocity_raw` is the sample of the window estimates at the centers and
    `variance (N, 2)` the variance of each of its components. `smooth` then sets
    `velocity`, the smoothed sample. The first and last times and half a window along each
    edge have no estimate.
    """

    def __init__(self, scalar, window_length, stride, smoothness=1.5):
        self.scalar = scalar
        self.smoothness = smoothness
        self.scaling = Scaling(scalar.points)
        # Neighboring rows are neighbors along x.
        self.spacing = (scalar.points.XY[1, 0] - scalar.points.XY[0, 0]).abs().item()
        self.half_width = round(window_length / (2 * self.spacing))
        self.center_step = max(1, round(stride / self.spacing))

    def fit(self, max_steps=200, lr=0.05, chunk=512, device="cpu"):
        """Fit every window, `chunk` windows at a time.

        Every window takes `max_steps` steps of Adam at learning rate `lr`.
        """
        points = self.scalar.points
        windows, centers, centers_grid = _window_rows(
            points.grid,
            self.half_width,
            self.center_step,
        )
        print(f"{len(windows)} windows of {windows.shape[1]} points each")
        TXY = self.scaling.to_model(points).to(device)
        Z = self.scalar.values.to(device)

        # The lengthscales of x and y start at the window's half width, and the one of
        # time at twice the whole time span, so the pattern starts nearly frozen.
        half_width_model = self.half_width * self.spacing / self.scaling.length_scale
        lengthscale = [2.0, half_width_model, half_width_model]

        velocities = []
        variances = []
        for start in range(0, len(centers), chunk):
            rows = windows[start : start + chunk].to(device)
            gp = DriftGP(len(rows), smoothness=self.smoothness, lengthscale=lengthscale)
            gp.to(device)
            mean, deviation = _window_scales(Z[rows])
            velocity, variance = _fit_windows(
                gp,
                TXY[rows],
                (Z[rows] - mean) / deviation,
                max_steps,
                lr,
            )
            velocities.append(velocity.cpu())
            variances.append(variance.cpu())
            # Each count overwrites the last, so the progress stays on one line.
            print(f"\rFitted {start + len(rows)} of {len(centers)} windows", end="", flush=True)
        print()

        # From model units to the units of the points.
        speed_scale = self.scaling.speed_scale
        self.points = points.replace(points.TXY[centers], grid=centers_grid)
        UV = speed_scale * torch.cat(velocities, dim=0)
        self.velocity_raw = VelocitySample(self.points, UV, self.points.velocity_units)
        self.variance = speed_scale**2 * torch.cat(variances, dim=0)

        unusable = self.variance.isinf().any(dim=-1).sum().item()
        print(f"{unusable} windows have no positive definite Fisher information", flush=True)

    def smooth(self, bandwidth):
        """Set `velocity` to `velocity_raw` smoothed with a Gaussian kernel `bandwidth` wide.

        `bandwidth` is in the length units of the points. A window with an infinite
        variance counts for nothing, and the velocity is NaN where no window counts.
        """
        grid = self.points.grid
        XY = self.points.XY.unflatten(0, grid)
        x = XY[0, 0, :, 0]
        y = XY[0, :, 0, 1]
        raw = self.velocity_raw.values.unflatten(0, grid)
        variance = self.variance.unflatten(0, grid)
        # A Gaussian of the distance is a product of one in x and one in y, so the sum
        # over the windows of a time is one matrix product along y and one along x.
        kernel_x = torch.exp(-(x[:, None] - x[None, :]).square() / (2 * bandwidth**2))
        kernel_y = torch.exp(-(y[:, None] - y[None, :]).square() / (2 * bandwidth**2))
        smoothed = []
        for component in range(2):
            weights = 1 / variance[:, :, :, component]
            weighted = weights * raw[:, :, :, component]
            numerator = kernel_y @ weighted @ kernel_x
            denominator = kernel_y @ weights @ kernel_x
            average = numerator / denominator
            average[denominator == 0] = float("nan")
            smoothed.append(average)
        UV = torch.stack(smoothed, dim=-1).flatten(0, 2)
        self.velocity = self.velocity_raw.replace(self.points, UV)
        missing = UV.isnan().any(dim=-1).sum().item()
        print(f"{missing} centers have no velocity after smoothing", flush=True)


class DriftGP(gpytorch.models.ExactGP):
    """One exact GP per window, with a Matérn covariance on (t, x - t u).

    Each window has its own velocity u, `velocity (n_windows, 1, 2)`, variance, noise
    variance, lengthscale of time, and lengthscale matrix of space, T T^T. T is lower
    triangular, with the lengthscales of x and y on its diagonal and
    `shear (n_windows, 1, 1)` times the lengthscale of x below it.

    `lengthscale` holds the starting lengthscales of time, x and y, in model units.
    """

    def __init__(self, n_windows, smoothness, lengthscale):
        batch_shape = torch.Size((n_windows,))
        likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=batch_shape)
        super().__init__(None, None, likelihood)
        self.likelihood.noise = 0.05

        # Every window starts at rest, with its lengthscales along x and y.
        self.velocity = nn.Parameter(torch.zeros(n_windows, 1, 2))
        self.shear = nn.Parameter(torch.zeros(n_windows, 1, 1))
        # Every window is standardized before fitting, so the mean is zero.
        self.mean_module = gpytorch.means.ZeroMean(batch_shape=batch_shape)

        kernel = gpytorch.kernels.MaternKernel(
            nu=smoothness,
            ard_num_dims=3,
            batch_shape=batch_shape,
        )
        kernel.lengthscale = torch.tensor(lengthscale)
        self.covar_module = gpytorch.kernels.ScaleKernel(kernel, batch_shape=batch_shape)
        self.covar_module.outputscale = 1.0

    def forward(self, TXY):
        """Return every window's prior distribution at `TXY (n_windows, n_points, 3)`."""
        T = TXY[:, :, :1]
        # Where each point was at time zero, if it moved at its window's velocity.
        shifted = TXY[:, :, 1:] - T * self.velocity
        x = shifted[:, :, :1]
        # Taking the shear times x from y, and dividing x and y by their lengthscales as
        # the kernel does, divides the position by T.
        y = shifted[:, :, 1:] - self.shear * x
        inputs = torch.cat((T, x, y), dim=-1)
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)


def _window_rows(grid, half_width, center_step):
    """Return the rows of the windows, the rows of their centers and the centers' grid.

    A center is a grid point with a full window around it: `half_width` points on each
    side in x and y, and one time before and one after. Along x and y the centers are
    those of `_center_positions`, at every time. The windows are `(n_windows, n_points)`
    and the centers' grid is (n_times, n_y, n_x).
    """
    n_t, n_y, n_x = grid
    t = torch.arange(1, n_t - 1)
    y = _center_positions(n_y, half_width, center_step)
    x = _center_positions(n_x, half_width, center_step)
    t_index, y_index, x_index = torch.meshgrid(t, y, x, indexing="ij")
    # The row of grid point (t, y, x), with x varying fastest.
    centers = (t_index * n_y * n_x + y_index * n_x + x_index).reshape(-1)

    step = torch.arange(-half_width, half_width + 1)
    t_step, y_step, x_step = torch.meshgrid(torch.arange(-1, 2), step, step, indexing="ij")
    offsets = (t_step * n_y * n_x + y_step * n_x + x_step).reshape(-1)
    windows = centers[:, None] + offsets[None, :]
    centers_grid = (len(t), len(y), len(x))
    return windows, centers, centers_grid


def _center_positions(n_side, half_width, center_step):
    """Return the grid positions of the centers along a side of `n_side` points.

    They are every `center_step`-th point, counted from the middle of the side, with
    `half_width` points on each side. Windows of every size then have their centers on
    the same points, and a larger window only loses those nearest the edges.
    """
    first = (n_side // 2) % center_step
    positions = torch.arange(first, n_side, center_step)
    inside = (positions >= half_width) & (positions < n_side - half_width)
    return positions[inside]


def _window_scales(Z):
    """Return the mean and standard deviation `(n_windows, 1)` of `Z (n_windows, n_points)`."""
    mean = Z.mean(dim=1, keepdim=True)
    deviation = Z.std(dim=1, keepdim=True)
    # A window where the scalar is constant has nothing to divide by and stays at 0.
    deviation[deviation == 0] = 1.0
    return mean, deviation


def _fit_windows(gp, TXY, Z, max_steps, lr):
    """Maximize the likelihood of every window at once.

    `TXY (n_windows, n_points, 3)` and `Z (n_windows, n_points)` are the points and the
    standardized values of every window. Return the velocities `(n_windows, 2)` and their
    variances `(n_windows, 2)` from the Fisher information, in model units.
    """
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    optimizer = torch.optim.Adam(gp.parameters(), lr=lr)
    gp.train()
    # In training mode GPyTorch only accepts its stored training inputs.
    gp.set_train_data(TXY, Z, strict=False)
    with exact():
        for step in range(max_steps):
            output = gp(TXY)
            # Windows share no parameters, so the sum fits each one on its own.
            loss = -mll(output, Z).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        variance = _velocity_variance(_fisher_information(gp, TXY))
        velocity = gp.velocity[:, 0, :].clone()
    return velocity, variance


def _covariance(TXY, velocity, shear, lengthscale, outputscale, smoothness):
    """Return the covariance `(n_windows, n, n)` of every window's points, without noise.

    It is the covariance of `DriftGP`, written as a function of its parameters:
    `TXY (n_windows, n, 3)`, `velocity (n_windows, 2)`, `shear (n_windows,)`,
    `lengthscale (n_windows, 3)` and `outputscale (n_windows,)`.
    """
    time_gap = TXY[:, :, None, 0] - TXY[:, None, :, 0]
    # The parts of the gap that are left once both points are carried to the same time.
    gap_x = TXY[:, :, None, 1] - TXY[:, None, :, 1] - time_gap * velocity[:, 0, None, None]
    gap_y = TXY[:, :, None, 2] - TXY[:, None, :, 2] - time_gap * velocity[:, 1, None, None]
    gap_y = gap_y - shear[:, None, None] * gap_x
    squared = (time_gap / lengthscale[:, 0, None, None]).square()
    squared = squared + (gap_x / lengthscale[:, 1, None, None]).square()
    squared = squared + (gap_y / lengthscale[:, 2, None, None]).square()
    # The floor keeps the derivative of the square root finite on the diagonal.
    distance = squared.clamp_min(1e-12).sqrt()
    return outputscale[:, None, None] * _matern(distance, smoothness)


def _matern(distance, smoothness):
    """Return the Matérn correlation at scaled distances, for smoothness 0.5, 1.5 or 2.5."""
    if smoothness == 0.5:
        return torch.exp(-distance)
    k = math.sqrt(2 * smoothness) * distance
    if smoothness == 1.5:
        return (1 + k) * torch.exp(-k)
    return (1 + k + k.square() / 3) * torch.exp(-k)


def _noisy_covariance(parameters, TXY, gp):
    """Return the covariance `(n, n)` of one window's points `TXY (n, 3)`, with the noise.

    `parameters (8,)` holds what the fit trains for the window: the velocity, the raw
    lengthscales of time, x and y, the raw variance, the raw noise variance and the shear.
    The constraints of `gp` turn the raw values into positive ones.
    """
    scale = gp.covar_module
    kernel = scale.base_kernel
    noise = gp.likelihood.noise_covar
    covariance = _covariance(
        TXY[None, :, :],
        parameters[None, :2],
        parameters[7:8],
        kernel.raw_lengthscale_constraint.transform(parameters[None, 2:5]),
        scale.raw_outputscale_constraint.transform(parameters[5:6]),
        kernel.nu,
    )
    noise_variance = noise.raw_noise_constraint.transform(parameters[6])
    identity = torch.eye(TXY.shape[0], dtype=TXY.dtype, device=TXY.device)
    return covariance[0] + noise_variance * identity


def _window_information(parameters, TXY, gp):
    """Return the Fisher information `(8, 8)` of one window, as in `_fisher_information`."""
    factor = torch.linalg.cholesky(_noisy_covariance(parameters, TXY, gp))
    derivatives = torch.func.jacfwd(_noisy_covariance)(parameters, TXY, gp).permute(2, 0, 1)
    # With S = L L^T, these are the symmetric matrices L^-1 dS L^-T. The trace is the sum
    # of the products of the entries of two of them.
    half = torch.linalg.solve_triangular(factor, derivatives, upper=False)
    whitened = torch.linalg.solve_triangular(factor, half.mT, upper=False).flatten(1)
    return whitened @ whitened.T / 2


def _fisher_information(gp, TXY):
    """Return the Fisher information `(n_windows, 8, 8)` of the parameters of every window.

    Its entries are I_ij = tr(S^-1 dS/di S^-1 dS/dj) / 2, where S is the covariance of the
    window's points, `TXY (n_windows, n_points, 3)`, with the noise, and i and j run over
    the parameters of `_noisy_covariance`.
    """
    parameters = torch.cat(
        (
            gp.velocity[:, 0, :],
            gp.covar_module.base_kernel.raw_lengthscale[:, 0, :],
            gp.covar_module.raw_outputscale[:, None],
            gp.likelihood.noise_covar.raw_noise,
            gp.shear[:, 0, :],
        ),
        dim=1,
    )
    # An eighth of the windows at a time keeps the memory below that of the fit. Double
    # precision, since the noise is far below the variance.
    at_once = max(1, len(TXY) // 8)
    all_windows = torch.func.vmap(_window_information, in_dims=(0, 0, None), chunk_size=at_once)
    return all_windows(parameters.double(), TXY.double(), gp)


def _velocity_variance(information):
    """Return the variances `(n_windows, 2)` of the velocity from the full information.

    They are the first two diagonal entries of the inverse of `information
    (n_windows, 8, 8)`, so they include the uncertainty of the other parameters. A window
    whose matrix is not positive definite gets an infinite variance.
    """
    factor, failed = torch.linalg.cholesky_ex(information)
    usable = failed == 0
    variance = torch.full_like(information[:, 0, :2], float("inf"))
    inverse = torch.cholesky_inverse(factor[usable])
    variance[usable] = inverse.diagonal(dim1=1, dim2=2)[:, :2]
    return variance.float()

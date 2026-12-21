"""Space-time drift model of Sahoo, Guinness and Reich (2022), a baseline for the transport GP."""

import gpytorch
import torch
from torch import nn

from .gp import _matern, exact
from .samples import VelocitySample
from .scaling import Scaling
from .units import KM


class Drift:
    """Turn a scalar sample into a velocity sample, one constant velocity per window.

    Within a window the scalar is a pattern W carried at one velocity u,
    Z(t, x) = W(t, x - t u), where W has a Matérn covariance in time and position.
    A window is a square of grid points at 3 consecutive times, centered on a grid point.
    In each one the scalar is standardized to mean 0 and standard deviation 1. Every
    window gets its own covariance parameters and its own u by maximum likelihood, and u
    belongs to the window's center. Each time is then smoothed with a Gaussian kernel
    that weights each window by the inverse of its variance from the Fisher information.
    Set `smoothness` to 0.5, 1.5 or 2.5.

    `window_length` is the side of the square, in the length units of the points. It is
    rounded to the nearest length that has whole grid steps on both sides of the center.
    `stride` is the distance between neighboring centers in x and y, in the same units and
    rounded to whole grid steps, at least one. In time the windows move one step at a time.

    The scalar must be on a regular grid. The centers of the full windows are the only
    points with an estimate, so the first and last times and at least half a window along
    each edge have none. `n_windows` and `points_per_window` give the number of windows and
    the size of each, and are printed on creation. After `fit`, `velocity` is the smoothed
    sample there, `velocity_raw` the estimate before smoothing, `variance (N, 2)` the
    variance of each raw component in squared units, and `bandwidth` the width of the
    smoothing kernel, which `choose_bandwidth` can choose.
    """

    def __init__(self, scalar, window_length, stride, smoothness=1.5):
        if scalar.values.isnan().any():
            raise ValueError("The scalar contains NaN values.")
        if scalar.points.grid is None:
            raise ValueError("The scalar must be on a regular grid to cut windows from it.")
        self.scalar = scalar
        self.smoothness = smoothness
        # Neighboring rows are neighbors along x.
        self.spacing = (scalar.points.XY[1, 0] - scalar.points.XY[0, 0]).abs().item()
        # The number of grid steps from the center of a window to its edge.
        half_width = round(window_length / (2 * self.spacing))
        if half_width < 1:
            raise ValueError("The window is too short to reach the grid points next to its center.")
        self.half_width = half_width
        # The number of grid steps from one center to the next.
        self.center_step = max(1, round(stride / self.spacing))

        # A window spans one time before and one after its center, and `half_width` grid
        # points on each side of it in x and y.
        n_times, n_y, n_x = scalar.points.grid
        side = 2 * half_width + 1
        centers_t = n_times - 2
        centers_y = len(range(half_width, n_y - half_width, self.center_step))
        centers_x = len(range(half_width, n_x - half_width, self.center_step))
        if centers_t < 1 or centers_y < 1 or centers_x < 1:
            raise ValueError("The grid is too small to hold one full window.")
        self.points_per_window = 3 * side**2
        self.n_windows = centers_t * centers_y * centers_x

        # The two lengths after rounding. The width is between a window's outermost points.
        width = 2 * half_width * self.spacing
        distance = self.center_step * self.spacing
        print(f"{self.n_windows} windows of {self.points_per_window} points each")
        print(f"  Window: 3 times of {side} x {side} grid points, {self._length(width)} wide")
        print(f"  Stride: {self._length(distance)}")

        self.scaling = Scaling(scalar.points)

    def fit(self, max_steps=200, lr=0.05, chunk=512, device="cpu"):
        """Fit every window, `chunk` windows at a time, then smooth.

        Each window takes `max_steps` steps of Adam at learning rate `lr`, on all of its
        points. The smoothing bandwidth is the window's half width; call `smooth` or
        `choose_bandwidth` to change it.
        """
        points = self.scalar.points
        windows, centers, centers_grid = _window_rows(
            points.grid,
            self.half_width,
            self.center_step,
        )
        TXY = self.scaling.to_model(points).to(device)
        Z = self.scalar.values.to(device)

        half_width_length = self.half_width * self.spacing
        half_width_model = half_width_length / self.scaling.length_scale
        # Positions start correlated across the window's half width. The time
        # lengthscale starts at twice the whole time span, so the pattern starts
        # nearly frozen as it drifts.
        lengthscale = [2.0, half_width_model, half_width_model]

        velocities = []
        variances = []
        others = []
        for start in range(0, len(centers), chunk):
            rows = windows[start : start + chunk].to(device)
            gp = DriftGP(len(rows), smoothness=self.smoothness, lengthscale=lengthscale)
            gp.to(device)
            mean, deviation = _window_scales(Z[rows])
            velocity, variance, other = _fit_windows(
                gp,
                TXY[rows],
                (Z[rows] - mean) / deviation,
                max_steps,
                lr,
            )
            velocities.append(velocity.cpu())
            variances.append(variance.cpu())
            others.append(other.cpu())
            # Each count overwrites the last one, so the progress stays on one line.
            print(f"\rFitted {start + len(rows)} of {len(centers)} windows", end="", flush=True)
        print()

        speed_scale = self.scaling.speed_scale
        self.points = points.replace(points.TXY[centers], grid=centers_grid)
        UV = speed_scale * torch.cat(velocities, dim=0)
        self.velocity_raw = VelocitySample(self.points, UV, self.points.velocity_units)
        self.variance = speed_scale**2 * torch.cat(variances, dim=0)
        # The parameters besides the velocity, in model units, as `_fit_windows` returns them.
        self.others = torch.cat(others, dim=0)

        unusable = self.variance.isinf().any(dim=-1).sum().item()
        print(f"{unusable} windows have no positive definite Fisher information", flush=True)
        self.smooth(half_width_length)

    def smooth(self, bandwidth):
        """Recompute `velocity` from `velocity_raw` with a Gaussian kernel `bandwidth` wide.

        Every window is weighted by the inverse of its variance, so a window with an
        infinite variance counts for nothing. Where no window counts, because they all have
        an infinite variance or are too far away for the kernel, the velocity is NaN, and
        the number of such centers is printed. `bandwidth` is in the length units.
        """
        UV = self._smoothed(bandwidth)
        self.bandwidth = bandwidth
        self.velocity = self.velocity_raw.replace(self.points, UV)
        missing = UV.isnan().any(dim=-1).sum().item()
        print(f"{missing} centers have no velocity after smoothing", flush=True)

    def choose_bandwidth(self, candidates):
        """Smooth with the candidate bandwidth that predicts the scalar best.

        The scalar at a center s and time t is predicted from the window around s at time
        t - 1, with the smoothed velocity at (s, t - 2), which comes from the times t - 3,
        t - 2 and t - 1, so the predicted time is never used. The prediction is the
        conditional mean under the drift covariance with that velocity and the other
        parameters of the window fitted at (s, t - 2). This needs at least 4 times. With 5,
        the winds at time 1 predict time 3 from time 2, and the winds at time 2 predict
        time 4 from time 3, counting from time 0.

        The error of a candidate is the mean squared prediction error over the centers and
        times where every candidate has a velocity. Like the fit, it uses the scalar
        standardized in each window, so it has no units. The error of persistence, which
        predicts the value at time t - 1, is printed next to it.

        `candidates` are in the length units of the points. Returns a dictionary with the
        error of each one.
        """
        n_times, n_y, n_x = self.scalar.points.grid
        if n_times < 4:
            raise ValueError(f"Choosing a bandwidth needs at least 4 times, not {n_times}.")
        windows, centers, centers_grid = _window_rows(
            self.scalar.points.grid,
            self.half_width,
            self.center_step,
        )
        # The centers at the last time have no later time to predict.
        n_predicted = (n_times - 3) * centers_grid[1] * centers_grid[2]

        velocities = {}
        usable = torch.ones(n_predicted, dtype=torch.bool)
        for bandwidth in candidates:
            UV = self._smoothed(bandwidth)[:n_predicted]
            velocities[bandwidth] = UV.double() / self.scaling.speed_scale
            usable = usable & UV.isfinite().all(dim=-1)
        if not usable.any():
            raise ValueError("No center has a smoothed velocity for every candidate.")

        windows = windows[:n_predicted][usable]
        centers = centers[:n_predicted][usable]
        others = self.others[:n_predicted][usable].double()
        TXY = self.scaling.to_model(self.scalar.points).double()
        Z = self.scalar.values.double()
        mean, deviation = _window_scales(Z[windows])
        # The last third of a window is its last time, t - 1. One time further is t.
        last = windows[:, -(self.points_per_window // 3) :]
        previous = centers + n_y * n_x
        target = centers + 2 * n_y * n_x
        given = (Z[last] - mean) / deviation
        truth = (Z[target] - mean[:, 0]) / deviation[:, 0]
        persistence = (Z[previous] - mean[:, 0]) / deviation[:, 0]

        errors = {}
        for bandwidth in candidates:
            velocity = velocities[bandwidth][usable]
            predictions = []
            # A few windows at a time, to limit the memory.
            for rows in torch.arange(len(centers)).split(512):
                prediction = _predict(
                    TXY[last[rows]],
                    given[rows],
                    TXY[target[rows]],
                    velocity[rows],
                    others[rows],
                    self.smoothness,
                )
                predictions.append(prediction)
            errors[bandwidth] = (torch.cat(predictions) - truth).square().mean().item()

        print(f"Mean squared error of {len(centers)} predictions")
        for bandwidth, error in errors.items():
            print(f"  Bandwidth {self._length(bandwidth)}: {error:.4g}")
        print(f"  Persistence: {(persistence - truth).square().mean().item():.4g}")
        best = min(errors, key=errors.get)
        print(f"Chosen bandwidth: {self._length(best)}")
        self.smooth(best)
        return errors

    def _smoothed(self, bandwidth):
        """Return the velocities `(N, 2)` smoothed with a Gaussian kernel, as in `smooth`."""
        grid = self.points.grid
        XY = self.points.XY.unflatten(0, grid)
        x = XY[0, 0, :, 0]
        y = XY[0, :, 0, 1]
        UV = self.velocity_raw.values.unflatten(0, grid)
        variance = self.variance.unflatten(0, grid)
        # A Gaussian of the distance is a product of one in x and one in y, so the sum over
        # all windows of a time is one matrix product along y and one along x.
        kernel_x = torch.exp(-(x[:, None] - x[None, :]).square() / (2 * bandwidth**2))
        kernel_y = torch.exp(-(y[:, None] - y[None, :]).square() / (2 * bandwidth**2))
        smoothed = []
        for component in range(2):
            weights = 1 / variance[:, :, :, component]
            weighted = weights * UV[:, :, :, component]
            numerator = kernel_y @ weighted @ kernel_x
            denominator = kernel_y @ weights @ kernel_x
            average = numerator / denominator
            average[denominator == 0] = float("nan")
            smoothed.append(average)
        return torch.stack(smoothed, dim=-1).flatten(0, 2)

    def _length(self, length):
        """Return the text for a length, in km if the points are in meters."""
        length_units = self.scalar.points.length_units
        if length_units == "m":
            return f"{length / KM:.4g} km"
        if length_units is None:
            return f"{length:.4g}"
        return f"{length:.4g} {length_units}"


class DriftGP(gpytorch.models.ExactGP):
    """One exact GP per window, with a Matérn covariance on (t, x - t u).

    `velocity (n_windows, 1, 2)` holds each window's own constant velocity u, in model
    units. Each window also has its own variance, its own noise variance and one
    lengthscale for each of time, x and y. `lengthscale` is their three starting values.
    """

    def __init__(self, n_windows, smoothness, lengthscale):
        batch_shape = torch.Size((n_windows,))
        likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=batch_shape)
        super().__init__(None, None, likelihood)
        self.likelihood.noise = 0.05

        # Every window starts at rest.
        self.velocity = nn.Parameter(torch.zeros(n_windows, 1, 2))
        # Every window is standardized before fitting, so the mean is fixed at zero.
        self.mean_module = gpytorch.means.ZeroMean(batch_shape=batch_shape)

        matern = gpytorch.kernels.MaternKernel(
            nu=smoothness,
            ard_num_dims=3,
            batch_shape=batch_shape,
        )
        matern.lengthscale = torch.tensor(lengthscale)
        self.covar_module = gpytorch.kernels.ScaleKernel(matern, batch_shape=batch_shape)
        self.covar_module.outputscale = 1.0

    def forward(self, TXY):
        """Return every window's prior distribution at `TXY (n_windows, n_points, 3)`."""
        T = TXY[:, :, :1]
        # Where each point was at time zero, if it moved at its window's velocity.
        shifted = TXY[:, :, 1:] - T * self.velocity
        inputs = torch.cat((T, shifted), dim=-1)
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)


def _window_rows(grid, half_width, center_step):
    """Return the rows of the windows, the rows of their centers and the centers' grid.

    A center is a grid point with a full window around it: `half_width` points on each
    side in x and y, and one time before and one after. The centers are every
    `center_step`-th such point along x and y, at every time. The windows have shape
    (n_windows, n_points) and the centers' grid is (n_times, n_y, n_x).
    """
    n_t, n_y, n_x = grid
    t = torch.arange(1, n_t - 1)
    y = torch.arange(half_width, n_y - half_width, center_step)
    x = torch.arange(half_width, n_x - half_width, center_step)
    t_index, y_index, x_index = torch.meshgrid(t, y, x, indexing="ij")
    # The row of grid point (t, y, x), with x varying fastest.
    centers = (t_index * n_y * n_x + y_index * n_x + x_index).reshape(-1)

    step = torch.arange(-half_width, half_width + 1)
    t_step, y_step, x_step = torch.meshgrid(torch.arange(-1, 2), step, step, indexing="ij")
    offsets = (t_step * n_y * n_x + y_step * n_x + x_step).reshape(-1)
    windows = centers[:, None] + offsets[None, :]
    centers_grid = (len(t), len(y), len(x))
    return windows, centers, centers_grid


def _window_scales(Z):
    """Return the mean and standard deviation `(n_windows, 1)` of `Z (n_windows, n_points)`."""
    mean = Z.mean(dim=1, keepdim=True)
    deviation = Z.std(dim=1, keepdim=True)
    # A window where the scalar is constant has nothing to divide by and stays at 0.
    deviation[deviation == 0] = 1.0
    return mean, deviation


def _fit_windows(gp, TXY, Z, max_steps, lr):
    """Maximize every window's exact likelihood at once.

    `TXY (n_windows, n_points, 3)` and `Z (n_windows, n_points)` hold every window's
    points.

    Returns the velocities `(n_windows, 2)`, their variances `(n_windows, 2)` from the
    Fisher information, and the other parameters `(n_windows, 5)`: the lengthscales of
    time, x and y, the variance and the noise variance. All are in model units. A window
    whose Fisher information is not positive definite gets an infinite variance.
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
        lengthscale = gp.covar_module.base_kernel.lengthscale[:, 0, :]
        outputscale = gp.covar_module.outputscale[:, None]
        others = torch.cat((lengthscale, outputscale, gp.likelihood.noise), dim=1)
        velocity = gp.velocity[:, 0, :].clone()
    return velocity, variance, others


def _covariance(TXY, other, velocity, lengthscale, outputscale, smoothness):
    """Return every window's covariance of two sets of points, the one of `DriftGP`.

    `TXY (n_windows, n, 3)` and `other (n_windows, m, 3)` give `(n_windows, n, m)`,
    without noise. `velocity` is `(n_windows, 2)`, `lengthscale` `(n_windows, 3)` and
    `outputscale` `(n_windows,)`.
    """
    time_gap = TXY[:, :, None, 0] - other[:, None, :, 0]
    squared = (time_gap / lengthscale[:, 0, None, None]).square()
    for axis in (1, 2):
        gap = TXY[:, :, None, axis] - other[:, None, :, axis]
        # The part of the gap that is left once both points are carried to the same time.
        gap = gap - time_gap * velocity[:, axis - 1, None, None]
        squared = squared + (gap / lengthscale[:, axis, None, None]).square()
    # The floor keeps the derivative of the square root finite on the diagonal.
    distance = squared.clamp_min(1e-12).sqrt()
    return outputscale[:, None, None] * _matern(distance, smoothness)


def _fisher_information(gp, TXY):
    """Return the Fisher information `(n_windows, 7, 7)` of all parameters of every window.

    Its entries are I_ij = tr(S^-1 dS/di S^-1 dS/dj) / 2, where S is the covariance of all
    points of the window, `TXY (n_windows, n_points, 3)`, with the noise. The parameters
    are the ones GPyTorch optimizes: the two velocity components and the raw values of the
    three lengthscales, the variance and the noise variance.
    """
    scale = gp.covar_module
    matern = scale.base_kernel
    noise = gp.likelihood.noise_covar
    parameters = torch.cat(
        (
            gp.velocity[:, 0, :],
            matern.raw_lengthscale[:, 0, :],
            scale.raw_outputscale[:, None],
            noise.raw_noise,
        ),
        dim=1,
    )
    identity = torch.eye(TXY.shape[1], dtype=torch.float64, device=TXY.device)

    def window_information(parameters, TXY):
        """Return the information `(7, 7)` of one window at its `parameters (7,)`."""

        def noisy_covariance(parameters):
            """Return S for these parameters."""
            covariance = _covariance(
                TXY[None],
                TXY[None],
                parameters[None, :2],
                matern.raw_lengthscale_constraint.transform(parameters[None, 2:5]),
                scale.raw_outputscale_constraint.transform(parameters[5:6]),
                matern.nu,
            )
            noise_variance = noise.raw_noise_constraint.transform(parameters[6])
            return covariance[0] + noise_variance * identity

        factor = torch.linalg.cholesky(noisy_covariance(parameters))
        derivatives = torch.func.jacfwd(noisy_covariance)(parameters).permute(2, 0, 1)
        # With S = L L^T, these are the symmetric matrices L^-1 dS L^-T. The trace is the sum
        # of the products of the entries of two of them.
        half = torch.linalg.solve_triangular(factor, derivatives, upper=False)
        whitened = torch.linalg.solve_triangular(factor, half.mT, upper=False).flatten(1)
        return whitened @ whitened.T / 2

    # An eighth of the windows at a time keeps the memory below that of the fit. With noise
    # far below the variance, single precision would lose too many digits.
    at_once = max(1, len(TXY) // 8)
    all_windows = torch.func.vmap(window_information, chunk_size=at_once)
    return all_windows(parameters.double(), TXY.double())


def _velocity_variance(information):
    """Return the variances `(n_windows, 2)` of the velocity from the full information.

    They are the first two diagonal entries of the inverse of `information
    (n_windows, 7, 7)`, so they include the uncertainty of the other parameters. A window
    whose matrix is not positive definite gets an infinite variance.
    """
    factor, failed = torch.linalg.cholesky_ex(information)
    usable = failed == 0
    variance = torch.full_like(information[:, 0, :2], float("inf"))
    inverse = torch.cholesky_inverse(factor[usable])
    variance[usable] = inverse.diagonal(dim1=1, dim2=2)[:, :2]
    return variance.float()


def _predict(TXY, Z, target, velocity, others, smoothness):
    """Return the conditional mean `(n_windows,)` of the scalar at one point per window.

    It is the mean at `target (n_windows, 3)` given the values `Z (n_windows, n_points)` at
    `TXY (n_windows, n_points, 3)`, under the drift covariance with `velocity
    (n_windows, 2)` and the other parameters `others (n_windows, 5)` of `_fit_windows`.
    """
    lengthscale = others[:, :3]
    outputscale = others[:, 3]
    noise = others[:, 4]
    covariance = _covariance(TXY, TXY, velocity, lengthscale, outputscale, smoothness)
    identity = torch.eye(TXY.shape[1], dtype=TXY.dtype)
    factor = torch.linalg.cholesky(covariance + noise[:, None, None] * identity)
    weights = torch.cholesky_solve(Z[:, :, None], factor)
    cross = _covariance(
        target[:, None, :],
        TXY,
        velocity,
        lengthscale,
        outputscale,
        smoothness,
    )
    return (cross @ weights)[:, 0, 0]

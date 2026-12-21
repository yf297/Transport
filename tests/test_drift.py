"""Tests of the variances, the smoothing and the bandwidth of the drift model."""

import contextlib
import io
import math
import unittest

import torch

import transport
from transport.drift import DriftGP, _covariance, _fisher_information, _velocity_variance
from transport.gp import _matern


def small_drift(n_times=5):
    """Return a drift model, not fitted, of a pattern that moves by (0.6, -0.4) per time."""
    points = transport.Points.from_grid(
        torch.arange(n_times, dtype=torch.float32),
        torch.arange(9, dtype=torch.float32),
        torch.arange(8, dtype=torch.float32),
    )
    a = points.XY[:, 0] - 0.6 * points.T
    b = points.XY[:, 1] + 0.4 * points.T
    values = torch.sin(0.9 * a) * torch.cos(0.7 * b) + 0.3 * torch.sin(1.7 * a + b)
    scalar = transport.ScalarSample(points, values, None)
    with contextlib.redirect_stdout(io.StringIO()):
        return transport.Drift(scalar, window_length=2, stride=1)


def fitted_drift(n_times=5):
    """Return the same drift model after a short fit."""
    drift = small_drift(n_times)
    with contextlib.redirect_stdout(io.StringIO()):
        drift.fit(max_steps=40)
    return drift


def random_gp(n_windows, n_points):
    """Return a drift GP with random parameters and random points for every window."""
    torch.manual_seed(0)
    gp = DriftGP(n_windows, smoothness=1.5, lengthscale=[2.0, 0.5, 0.5])
    with torch.no_grad():
        for parameter in gp.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return gp, torch.rand(n_windows, n_points, 3)


class FisherInformationTest(unittest.TestCase):
    """Check the variances of the velocity."""

    def test_covariance(self):
        """The covariance written out here is the one of the GP that is fitted."""
        gp, TXY = random_gp(3, 20)
        with torch.no_grad():
            expected = gp.forward(TXY).covariance_matrix
            covariance = _covariance(
                TXY,
                TXY,
                gp.velocity[:, 0, :],
                gp.covar_module.base_kernel.lengthscale[:, 0, :],
                gp.covar_module.outputscale,
                1.5,
            )
        self.assertLess((covariance - expected).abs().max().item(), 1e-5)

    def test_variance(self):
        """The variances match the traces written out for one window at a time.

        The reference uses the logarithms of the positive parameters, not the raw values,
        which must not change the variance of the velocity.
        """
        gp, TXY = random_gp(3, 20)
        with torch.no_grad():
            variance = _velocity_variance(_fisher_information(gp, TXY))
        for window in range(3):
            X = TXY[window].double()
            positive = torch.cat(
                (
                    gp.covar_module.base_kernel.lengthscale[window, 0],
                    gp.covar_module.outputscale[window : window + 1],
                    gp.likelihood.noise[window],
                )
            )
            start = torch.cat((gp.velocity[window, 0], positive.log())).detach().double()

            def noisy_covariance(parameters):
                """Return the covariance of one window with its noise."""
                shifted = X[:, 1:] - X[:, :1] * parameters[:2]
                inputs = torch.cat((X[:, :1], shifted), dim=1) / parameters[2:5].exp()
                squared = (inputs[:, None] - inputs[None, :]).square().sum(-1)
                distance = squared.clamp_min(1e-12).sqrt()
                noise = parameters[6].exp() * torch.eye(len(X), dtype=X.dtype)
                return parameters[5].exp() * _matern(distance, 1.5) + noise

            inverse = torch.linalg.inv(noisy_covariance(start))
            derivatives = torch.autograd.functional.jacobian(noisy_covariance, start)
            information = torch.empty(7, 7, dtype=X.dtype)
            for i in range(7):
                for j in range(7):
                    left = inverse @ derivatives[:, :, i]
                    right = inverse @ derivatives[:, :, j]
                    information[i, j] = torch.trace(left @ right) / 2
            expected = torch.linalg.inv(information).diagonal()[:2].float()
            self.assertTrue(torch.allclose(variance[window], expected, rtol=1e-3))
            # The inverse of the velocity block alone would be too small.
            block = torch.linalg.inv(information[:2, :2]).diagonal().float()
            self.assertTrue((variance[window] > block).all())

    def test_not_positive_definite(self):
        """A window that says nothing about the velocity gets an infinite variance."""
        gp, TXY = random_gp(3, 20)
        # At a single time, zero, the velocity has no effect on the covariance.
        TXY[1, :, 0] = 0.0
        with torch.no_grad():
            variance = _velocity_variance(_fisher_information(gp, TXY))
        self.assertTrue(variance[1].isinf().all())
        self.assertTrue(variance[[0, 2]].isfinite().all())


class SmoothTest(unittest.TestCase):
    """Check the smoothing with made-up raw estimates."""

    def setUp(self):
        """Give a drift model random velocities and variances instead of a fit."""
        drift = small_drift()
        points = drift.scalar.points
        # The centers are the points at least one step inside, in time and in space.
        inside = points.TXY.unflatten(0, points.grid)[1:-1, 1:-1, 1:-1]
        drift.points = points.replace(inside.flatten(0, 2), tuple(inside.shape[:3]))
        generator = torch.Generator().manual_seed(0)
        n_centers = len(drift.points.TXY)
        UV = torch.randn(n_centers, 2, generator=generator)
        drift.velocity_raw = transport.VelocitySample(drift.points, UV, None)
        drift.variance = 0.1 + torch.rand(n_centers, 2, generator=generator)
        drift.variance[::7] = float("inf")
        self.drift = drift

    def smooth(self, bandwidth):
        """Smooth and return what was printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.drift.smooth(bandwidth)
        return output.getvalue()

    def test_double_loop(self):
        """The smoothed velocity is the weighted average of Appendix B, center by center."""
        bandwidth = 1.3
        self.assertIn("0 centers", self.smooth(bandwidth))
        T, X, Y = self.drift.points.TXY.T.tolist()
        raw = self.drift.velocity_raw.values.tolist()
        variance = self.drift.variance.tolist()
        for s in range(len(T)):
            for component in range(2):
                numerator = 0.0
                denominator = 0.0
                for other in range(len(T)):
                    if T[other] != T[s]:
                        continue
                    squared = (X[s] - X[other]) ** 2 + (Y[s] - Y[other]) ** 2
                    weight = math.exp(-squared / (2 * bandwidth**2)) / variance[other][component]
                    numerator += weight * raw[other][component]
                    denominator += weight
                smoothed = self.drift.velocity.values[s, component].item()
                self.assertAlmostEqual(smoothed, numerator / denominator, places=5)

    def test_no_usable_window(self):
        """A time where every variance is infinite gives NaN, and the others do not."""
        n_times, n_y, n_x = self.drift.points.grid
        self.drift.variance[: n_y * n_x] = float("inf")
        self.assertIn(f"{n_y * n_x} centers", self.smooth(1.3))
        velocity = self.drift.velocity.values
        self.assertTrue(velocity[: n_y * n_x].isnan().all())
        self.assertTrue(velocity[n_y * n_x :].isfinite().all())


class ChooseBandwidthTest(unittest.TestCase):
    """Check the choice of the bandwidth by prediction."""

    def test_errors(self):
        """The errors match predictions made one center at a time, and the best one is set."""
        drift = fitted_drift()
        candidates = [0.5, 1.0, 3.0]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            errors = drift.choose_bandwidth(candidates)
        self.assertEqual(list(errors), candidates)

        TXY = drift.scalar.points.TXY.double()
        Z = drift.scalar.values.double()
        T, X, Y = TXY.T
        scaling = drift.scaling
        persistence = []
        for bandwidth in candidates:
            squares = []
            persistence = []
            for row, center in enumerate(drift.points.TXY.double()):
                t, x, y = center.tolist()
                # The winds at time 3 would predict time 5, which does not exist.
                if t > 2:
                    continue
                near = ((X - x).abs() < 1.5) & ((Y - y).abs() < 1.5)
                window = near & ((T - t).abs() < 1.5)
                mean = Z[window].mean()
                deviation = Z[window].std()
                here = (X == x) & (Y == y)
                given = (Z[near & (T == t + 1)] - mean) / deviation
                before = (Z[here & (T == t + 1)] - mean) / deviation
                truth = (Z[here & (T == t + 2)] - mean) / deviation
                persistence.append((before - truth).square())

                # The joint covariance of the predicted point, first, and the given ones.
                inputs = torch.cat((TXY[here & (T == t + 2)], TXY[near & (T == t + 1)]))
                velocity = drift._smoothed(bandwidth)[row].double()
                inputs[:, 1:] = inputs[:, 1:] - inputs[:, :1] * velocity
                others = drift.others[row].double()
                units = [scaling.time_scale, scaling.length_scale, scaling.length_scale]
                inputs = inputs / (others[:3] * torch.tensor(units).double())
                joint = others[3] * _matern(torch.cdist(inputs, inputs), 1.5)
                noisy = joint[1:, 1:] + others[4] * torch.eye(9, dtype=joint.dtype)
                prediction = joint[:1, 1:] @ torch.linalg.solve(noisy, given)
                squares.append((prediction - truth).square())
            # 2 predicted times of 6 x 7 centers.
            self.assertEqual(len(squares), 84)
            expected = torch.cat(squares).mean().item()
            self.assertAlmostEqual(errors[bandwidth], expected, delta=1e-4 * expected)

        error = torch.cat(persistence).mean().item()
        self.assertIn(f"Persistence: {error:.4g}", output.getvalue())
        self.assertLess(min(errors.values()), error)
        best = min(errors, key=errors.get)
        self.assertEqual(drift.bandwidth, best)
        self.assertTrue(torch.equal(drift.velocity.values, drift._smoothed(best)))

    def test_too_few_times(self):
        """Three times leave nothing to predict."""
        drift = fitted_drift(n_times=3)
        with self.assertRaisesRegex(ValueError, "at least 4 times, not 3"):
            drift.choose_bandwidth([1.0])


if __name__ == "__main__":
    unittest.main()

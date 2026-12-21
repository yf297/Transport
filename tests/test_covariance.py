"""Tests of the covariance of `TransportGP`, with its amplitude and lengthscale factors."""

import unittest
from unittest import mock

import gpytorch
import torch

import transport
from transport.gp import SpatialFactor


def small_scalar():
    """Return random values on a grid of 3 times, 9 rows and 12 columns."""
    points = transport.Points.from_grid(
        torch.arange(3, dtype=torch.float32),
        torch.arange(12, dtype=torch.float32),
        torch.arange(9, dtype=torch.float32),
    )
    generator = torch.Generator()
    values = torch.randn(len(points.TXY), generator=generator)
    return transport.ScalarSample(points, values, None)


def small_gp(scalar, per_side, smoothness=1.5):
    """Return a small GP whose two factors have `per_side` x `per_side` centers each."""
    torch.manual_seed(0)
    flow = transport.NeuralFlow(transport.Scaling(scalar.points), hidden=8, depth=2, n_blocks=2)
    return transport.TransportGP(
        flow,
        smoothness=smoothness,
        mean=0.0,
        variance=1.0,
        lengthscale=3.0,
        time_lengthscale=3.0,
        noise_variance=0.1,
        amplitude_per_side=per_side,
        lengthscale_per_side=per_side,
    )


class SpatialFactorTest(unittest.TestCase):
    """Check a factor on its own."""

    def setUp(self):
        """Make a scaling and its points in model units."""
        points = small_scalar().points
        self.scaling = transport.Scaling(points)
        self.TXY = self.scaling.to_model(points)

    def test_centers(self):
        """The centers are the middles of equal cells over the x-y extent of the points."""
        factor = SpatialFactor(self.scaling, per_side=4)
        lower = self.TXY[:, 1:].amin(dim=0)
        upper = self.TXY[:, 1:].amax(dim=0)
        widths = (upper - lower) / 4
        self.assertEqual(factor.centers.shape, (16, 2))
        for axis in (0, 1):
            expected = lower[axis] + widths[axis] * (torch.arange(4) + 0.5)
            coordinates = factor.centers[:, axis].unique()
            self.assertTrue(torch.allclose(coordinates, expected, atol=1e-6))
        self.assertAlmostEqual(factor.spacing, widths.max().item(), places=5)

    def test_values(self):
        """The values follow the formula, written out one position at a time."""
        factor = SpatialFactor(self.scaling, per_side=3)
        with torch.no_grad():
            factor.coef.normal_()
            A = self.TXY[::20, 1:]
            values = factor(A)
            for row, position in enumerate(A):
                squared = ((position - factor.centers) ** 2).sum(dim=1)
                bumps = torch.exp(-squared / (2 * factor.spacing**2))
                average = (bumps * factor.coef).sum() / bumps.sum()
                expected = torch.exp(average - factor.coef.mean())
                self.assertAlmostEqual(values[row].item(), expected.item(), places=5)

    def test_single_center(self):
        """One center gives a factor of 1 whatever its coefficient, and nothing to train."""
        factor = SpatialFactor(self.scaling, per_side=1)
        torch.nn.init.constant_(factor.coef, 0.7)
        values = factor(self.TXY[:, 1:])
        self.assertTrue(torch.allclose(values, torch.ones(len(self.TXY)), atol=1e-6))
        values.square().sum().backward()
        self.assertAlmostEqual(factor.coef.grad.item(), 0.0, places=3)


class CovarianceTest(unittest.TestCase):
    """Check the covariance and how the fit trains it."""

    def setUp(self):
        """Make a scalar, and its points and values in model units."""
        self.scalar = small_scalar()
        self.TXY = transport.Scaling(self.scalar.points).to_model(self.scalar.points)
        self.Z = self.scalar.values

    def test_constant_factors(self):
        """With factors of 1 the covariance is that of GPyTorch's Matérn."""
        # Double precision, because GPyTorch loses digits at short distances.
        TXY = self.TXY.double()
        for smoothness in (0.5, 1.5, 2.5):
            for per_side in (1, 3):
                with self.subTest(smoothness=smoothness, per_side=per_side):
                    gp = small_gp(self.scalar, per_side, smoothness=smoothness).double()
                    gp.covar_module.outputscale = 1.7
                    # The lengthscales of time and space.
                    gp.matern.lengthscale = torch.tensor([1.5, 0.4]).double()
                    matern = gpytorch.kernels.MaternKernel(nu=smoothness, ard_num_dims=3).double()
                    matern.lengthscale = torch.tensor([1.5, 0.4, 0.4]).double()
                    with torch.no_grad():
                        lagrangian = gp.flow.evaluate(TXY)
                        expected = 1.7 * matern(lagrangian).to_dense()
                        covariance = gp.forward(TXY).covariance_matrix
                    self.assertLess((covariance - expected).abs().max().item(), 1e-5)

    def test_varying_factors(self):
        """With random factors the covariance is symmetric and positive definite."""
        gp = small_gp(self.scalar, 3)
        gp.covar_module.outputscale = 1.7
        amplitude = gp.covar_module.amplitude
        with torch.no_grad():
            amplitude.coef.normal_()
            gp.covar_module.lengthscale_factor.coef.normal_()
            covariance = gp.forward(self.TXY).covariance_matrix
            s = amplitude(gp.flow.evaluate(self.TXY)[:, 1:])
            noise = gp.likelihood.noise * torch.eye(len(self.Z))
            factor = torch.linalg.cholesky(covariance + noise)
        self.assertTrue(torch.allclose(covariance, covariance.T, atol=1e-6))
        self.assertTrue(torch.allclose(covariance.diagonal(), 1.7 * s.square(), rtol=1e-4))
        self.assertTrue(factor.isfinite().all())

    def test_gradients_on_a_center(self):
        """All gradients are finite when points at time zero lie exactly on centers."""
        gp = small_gp(self.scalar, 3)
        rows = torch.arange(9) * 10
        factors = (gp.covar_module.amplitude, gp.covar_module.lengthscale_factor)
        for factor in factors:
            factor.centers.copy_(self.TXY[rows, 1:])
        with torch.no_grad():
            A = gp.flow.evaluate(self.TXY)[:, 1:]
        self.assertTrue(torch.equal(A[rows], factors[0].centers))

        gp.loss(self.TXY, self.Z).backward()
        for name, parameter in gp.named_parameters():
            self.assertTrue(parameter.grad.isfinite().all(), name)
        for factor in factors:
            self.assertGreater(factor.coef.grad.abs().max().item(), 0)

    def test_singular_without_noise(self):
        """The loss is finite when only the noise makes the covariance invertible."""
        gp = small_gp(self.scalar, 3)
        # Taking every point twice makes the covariance without noise singular.
        TXY = torch.cat((self.TXY, self.TXY))
        Z = torch.cat((self.Z, self.Z))
        self.assertTrue(gp.loss(TXY, Z).isfinite().item())

    def test_optimizer_groups(self):
        """The fit trains both factors in the covariance group, and every parameter once."""
        gp = small_gp(self.scalar, 3)
        optimizers = []
        adam = torch.optim.Adam

        def recording_adam(groups):
            optimizers.append(adam(groups))
            return optimizers[-1]

        with mock.patch("torch.optim.Adam", recording_adam):
            transport.fit_scalar(gp, self.scalar, max_steps=2, log_every=0)
        names = {}
        for group in optimizers[0].param_groups:
            for parameter in group["params"]:
                names[id(parameter)] = group["name"]
        for factor in (gp.covar_module.amplitude, gp.covar_module.lengthscale_factor):
            self.assertEqual(names[id(factor.coef)], "covariance")
            self.assertGreater(factor.coef.abs().max().item(), 0)
        self.assertEqual(len(names), len(list(gp.parameters())))

    def test_samples(self):
        """The samples and ranges are in the units of the points."""
        gp = small_gp(self.scalar, 1)
        lengthscale = gp.lengthscale_sample(self.scalar.points).values
        amplitude = gp.amplitude_sample(self.scalar.points).values
        self.assertTrue(torch.allclose(lengthscale, torch.tensor(3.0)))
        self.assertTrue(torch.allclose(amplitude, torch.tensor(1.0)))
        for value in gp.lengthscale_range:
            self.assertAlmostEqual(value, 3.0, places=4)


if __name__ == "__main__":
    unittest.main()

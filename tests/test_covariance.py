"""Tests of the covariance of `TransportGP`."""

import math
import unittest
from unittest import mock

import gpytorch
import torch

import transport
from transport.model.gp import matern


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


def lagrangian_points(gp, TXY):
    """Return the points (t, w(a)) at which the kernel of `gp` is taken for `TXY`."""
    position = gp.flow(TXY)
    warped = gp.warp(position)
    return torch.cat((TXY[:, :1], warped), dim=-1)


def small_gp(scalar, smoothness=1.5):
    """Return a small GP."""
    torch.manual_seed(0)
    flow = transport.NeuralFlow(transport.Scaling(scalar.points), hidden=8, depth=2, n_blocks=2)
    warp = transport.NeuralWarp(hidden=4, depth=1, n_blocks=1)
    return transport.TransportGP(
        flow,
        warp,
        smoothness=smoothness,
        mean=0.0,
        variance=1.0,
        lengthscale=3.0,
        time_lengthscale=3.0,
        noise_variance=0.1,
    )


class CovarianceTest(unittest.TestCase):
    """Check the covariance and how the fit trains it."""

    def setUp(self):
        """Make a scalar, and its points and values in model units."""
        self.scalar = small_scalar()
        self.TXY = transport.Scaling(self.scalar.points).to_model(self.scalar.points)
        self.Z = self.scalar.values

    def test_matern(self):
        """The covariance is GPyTorch's Matérn, with one lengthscale for x and y."""
        # Double precision, because GPyTorch loses digits at short distances.
        TXY = self.TXY.double()
        for smoothness in (0.5, 1.5, 2.5):
            with self.subTest(smoothness=smoothness):
                gp = small_gp(self.scalar, smoothness=smoothness).double()
                gp.covar_module.outputscale = 1.7
                kernel = gp.covar_module.base_kernel
                stationary = gpytorch.kernels.MaternKernel(nu=smoothness, ard_num_dims=3)
                stationary = stationary.double()
                stationary.lengthscale = torch.tensor([1.5, 0.4, 0.4]).double()
                with torch.no_grad():
                    kernel.log_time_lengthscale.fill_(math.log(1.5))
                    kernel.log_space_lengthscale.fill_(math.log(0.4))
                    lagrangian = lagrangian_points(gp, TXY)
                    expected = 1.7 * stationary(lagrangian).to_dense()
                    covariance = gp.forward(TXY).covariance_matrix
                self.assertLess((covariance - expected).abs().max().item(), 1e-5)

    def test_pairs(self):
        """The kernel follows the formula, written out pair by pair."""
        for smoothness in (0.5, 1.5, 2.5):
            with self.subTest(smoothness=smoothness):
                gp = small_gp(self.scalar, smoothness=smoothness).double()
                kernel = gp.covar_module.base_kernel
                with torch.no_grad():
                    kernel.log_time_lengthscale.fill_(math.log(1.5))
                    kernel.log_space_lengthscale.fill_(math.log(0.4))
                    first = lagrangian_points(gp, self.TXY[::17].double())
                    second = lagrangian_points(gp, self.TXY[5::23].double())
                    values = kernel.forward(first, second)
                    for i, point in enumerate(first):
                        for j, other in enumerate(second):
                            gap = point[1:] - other[1:]
                            squared = ((point[0] - other[0]) / 1.5) ** 2
                            squared = squared + (gap @ gap) / 0.4**2
                            expected = matern(squared.sqrt(), smoothness)
                            # A point paired with itself is off by the floor on the distance.
                            self.assertAlmostEqual(values[i, j].item(), expected.item(), places=5)

                    # With `diag`, each point is paired with the same point of the other set.
                    paired = kernel.forward(first[: len(second)], second, diag=True)
                    self.assertTrue(torch.allclose(paired, values[: len(second)].diagonal()))

    def test_positive_definite(self):
        """The covariance is symmetric and positive definite, with the variance on its diagonal."""
        gp = small_gp(self.scalar)
        gp.covar_module.outputscale = 1.7
        with torch.no_grad():
            covariance = gp.forward(self.TXY).covariance_matrix
            noise = gp.likelihood.noise * torch.eye(len(self.Z))
            factor = torch.linalg.cholesky(covariance + noise)
        self.assertTrue(torch.allclose(covariance, covariance.T, atol=1e-6))
        self.assertTrue(torch.allclose(covariance.diagonal(), torch.tensor(1.7), rtol=1e-4))
        self.assertTrue(factor.isfinite().all())

    def test_loss(self):
        """The loss is the negative log density of the values, with the noise, per point."""
        gp = small_gp(self.scalar)
        with torch.no_grad(), transport.model.gp.exact():
            loss = gp.loss(self.TXY, self.Z)
            covariance = gp.forward(self.TXY).covariance_matrix
            noisy = covariance + gp.likelihood.noise * torch.eye(len(self.Z))
            normal = torch.distributions.MultivariateNormal(torch.zeros(len(self.Z)), noisy)
            expected = -normal.log_prob(self.Z) / len(self.Z)
        self.assertAlmostEqual(loss.item(), expected.item(), places=4)

    def test_gradients(self):
        """All gradients are finite, and the lengthscale of space has one."""
        gp = small_gp(self.scalar)
        gp.loss(self.TXY, self.Z).backward()
        for name, parameter in gp.named_parameters():
            self.assertTrue(parameter.grad.isfinite().all(), name)
        kernel = gp.covar_module.base_kernel
        self.assertGreater(kernel.log_space_lengthscale.grad.abs().item(), 0)

    def test_singular_without_noise(self):
        """The loss is finite when only the noise makes the covariance invertible."""
        gp = small_gp(self.scalar)
        # Taking every point twice makes the covariance without noise singular.
        TXY = torch.cat((self.TXY, self.TXY))
        Z = torch.cat((self.Z, self.Z))
        self.assertTrue(gp.loss(TXY, Z).isfinite().item())

    def test_optimizer_groups(self):
        """The fit trains both lengthscales in the covariance group, and every parameter once."""
        gp = small_gp(self.scalar)
        start = gp.covar_module.base_kernel.log_space_lengthscale.clone()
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
        kernel = gp.covar_module.base_kernel
        self.assertEqual(names[id(kernel.log_space_lengthscale)], "covariance")
        self.assertEqual(names[id(kernel.log_time_lengthscale)], "covariance")
        self.assertGreater((kernel.log_space_lengthscale - start).abs().item(), 0)
        self.assertEqual(len(names), len(list(gp.parameters())))

    def test_units(self):
        """The lengthscales of space and time are in the units of the points."""
        gp = small_gp(self.scalar)
        self.assertAlmostEqual(gp.lengthscale, 3.0, places=4)
        self.assertAlmostEqual(gp.time_lengthscale, 3.0, places=4)


if __name__ == "__main__":
    unittest.main()

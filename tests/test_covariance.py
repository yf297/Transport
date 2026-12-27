"""Tests of the covariance of `TransportGP`, with its lengthscale matrix."""

import unittest
from unittest import mock

import gpytorch
import torch

import transport
from transport.model.gp import LengthscaleMatrix, matern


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
    """Return a small GP whose lengthscale matrix has `per_side` x `per_side` centers."""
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
        lengthscale_per_side=per_side,
    )


def full(matrix):
    """Return symmetric matrices kept as `(N, 3)` as `(N, 2, 2)`."""
    xx, xy, yy = matrix.unbind(-1)
    top = torch.stack((xx, xy), dim=-1)
    bottom = torch.stack((xy, yy), dim=-1)
    return torch.stack((top, bottom), dim=-2)


class LengthscaleMatrixTest(unittest.TestCase):
    """Check a lengthscale matrix on its own."""

    def setUp(self):
        """Make a scaling and its points in model units."""
        points = small_scalar().points
        self.scaling = transport.Scaling(points)
        self.TXY = self.scaling.to_model(points)

    def test_centers(self):
        """The centers are the middles of equal cells over the x-y extent of the points."""
        matrix = LengthscaleMatrix(self.scaling, per_side=4, lengthscale=0.5)
        lower = self.TXY[:, 1:].amin(dim=0)
        upper = self.TXY[:, 1:].amax(dim=0)
        widths = (upper - lower) / 4
        self.assertEqual(matrix.centers.shape, (16, 2))
        for axis in (0, 1):
            expected = lower[axis] + widths[axis] * (torch.arange(4) + 0.5)
            coordinates = matrix.centers[:, axis].unique()
            self.assertTrue(torch.allclose(coordinates, expected, atol=1e-6))
        self.assertAlmostEqual(matrix.width, widths.max().item() / 2, places=5)

    def test_start(self):
        """Every matrix starts at the squared lengthscale times the identity."""
        matrix = LengthscaleMatrix(self.scaling, per_side=3, lengthscale=0.5)
        with torch.no_grad():
            values = matrix(self.TXY[:, 1:])
        expected = torch.tensor([0.25, 0.0, 0.25]).expand(len(self.TXY), 3)
        self.assertTrue(torch.allclose(values, expected, atol=1e-6))
        for value in matrix.range():
            self.assertAlmostEqual(value, 0.5, places=5)

    def test_values(self):
        """The values follow the formula, written out one position at a time."""
        matrix = LengthscaleMatrix(self.scaling, per_side=3, lengthscale=0.5)
        with torch.no_grad():
            matrix.coef.normal_()
            A = self.TXY[::20, 1:]
            values = full(matrix(A))
            triangles = torch.zeros(9, 2, 2)
            triangles[:, 0, 0] = matrix.coef[:, 0].exp()
            triangles[:, 1, 0] = matrix.coef[:, 1]
            triangles[:, 1, 1] = matrix.coef[:, 2].exp()
            products = triangles @ triangles.mT
            for row, position in enumerate(A):
                squared = ((position - matrix.centers) ** 2).sum(dim=1)
                bumps = torch.exp(-squared / matrix.width**2)
                expected = (bumps[:, None, None] * products).sum(dim=0) / bumps.sum()
                self.assertTrue(torch.allclose(values[row], expected, atol=1e-5))
                # Positive definite.
                self.assertGreater(torch.linalg.eigvalsh(values[row]).min().item(), 0)

    def test_range(self):
        """The range holds the square roots of the smallest and largest eigenvalue."""
        matrix = LengthscaleMatrix(self.scaling, per_side=1, lengthscale=0.5)
        with torch.no_grad():
            matrix.coef.copy_(torch.tensor([[0.3, -0.8, -0.2]]))
            eigenvalues = torch.linalg.eigvalsh(full(matrix(matrix.centers)))
        low, high = matrix.range()
        self.assertAlmostEqual(low, eigenvalues.min().sqrt().item(), places=5)
        self.assertAlmostEqual(high, eigenvalues.max().sqrt().item(), places=5)
        self.assertGreater(high, low)


class CovarianceTest(unittest.TestCase):
    """Check the covariance and how the fit trains it."""

    def setUp(self):
        """Make a scalar, and its points and values in model units."""
        self.scalar = small_scalar()
        self.TXY = transport.Scaling(self.scalar.points).to_model(self.scalar.points)
        self.Z = self.scalar.values

    def test_constant_matrix(self):
        """With the same round matrix everywhere the covariance is GPyTorch's Matérn."""
        # Double precision, because GPyTorch loses digits at short distances.
        TXY = self.TXY.double()
        for smoothness in (0.5, 1.5, 2.5):
            for per_side in (1, 3):
                with self.subTest(smoothness=smoothness, per_side=per_side):
                    gp = small_gp(self.scalar, per_side, smoothness=smoothness).double()
                    gp.covar_module.outputscale = 1.7
                    kernel = gp.covar_module.base_kernel
                    kernel.lengthscale = 1.5
                    stationary = gpytorch.kernels.MaternKernel(nu=smoothness, ard_num_dims=3)
                    stationary = stationary.double()
                    stationary.lengthscale = torch.tensor([1.5, 0.4, 0.4]).double()
                    with torch.no_grad():
                        kernel.lengthscale_matrix.coef[:, 0] = torch.tensor(0.4).log()
                        kernel.lengthscale_matrix.coef[:, 2] = torch.tensor(0.4).log()
                        lagrangian = gp.flow.evaluate(TXY)
                        expected = 1.7 * stationary(lagrangian).to_dense()
                        covariance = gp.forward(TXY).covariance_matrix
                    self.assertLess((covariance - expected).abs().max().item(), 1e-5)

    def test_pairs(self):
        """With random matrices the kernel follows the formula, written out pair by pair."""
        for smoothness in (0.5, 1.5, 2.5):
            with self.subTest(smoothness=smoothness):
                gp = small_gp(self.scalar, 3, smoothness=smoothness).double()
                kernel = gp.covar_module.base_kernel
                kernel.lengthscale = 1.5
                with torch.no_grad():
                    kernel.lengthscale_matrix.coef.normal_()
                    first = gp.flow.evaluate(self.TXY[::17].double())
                    second = gp.flow.evaluate(self.TXY[5::23].double())
                    values = kernel.forward(first, second)
                    matrices_first = full(kernel.lengthscale_matrix(first[:, 1:]))
                    matrices_second = full(kernel.lengthscale_matrix(second[:, 1:]))
                    for i, point in enumerate(first):
                        for j, other in enumerate(second):
                            mean = (matrices_first[i] + matrices_second[j]) / 2
                            gap = point[1:] - other[1:]
                            squared = ((point[0] - other[0]) / 1.5) ** 2
                            squared = squared + gap @ torch.linalg.solve(mean, gap)
                            front = torch.linalg.det(matrices_first[i]) ** 0.25
                            front = front * torch.linalg.det(matrices_second[j]) ** 0.25
                            front = front / torch.linalg.det(mean) ** 0.5
                            expected = front * matern(squared.sqrt(), smoothness)
                            # A point paired with itself is off by the floor on the distance.
                            self.assertAlmostEqual(values[i, j].item(), expected.item(), places=5)

                    # With `diag`, each point is paired with the same point of the other set.
                    paired = kernel.forward(first[: len(second)], second, diag=True)
                    self.assertTrue(torch.allclose(paired, values[: len(second)].diagonal()))

    def test_varying_matrix(self):
        """With random matrices the covariance is symmetric and positive definite."""
        gp = small_gp(self.scalar, 3)
        gp.covar_module.outputscale = 1.7
        with torch.no_grad():
            gp.covar_module.base_kernel.lengthscale_matrix.coef.normal_()
            covariance = gp.forward(self.TXY).covariance_matrix
            noise = gp.likelihood.noise * torch.eye(len(self.Z))
            factor = torch.linalg.cholesky(covariance + noise)
        self.assertTrue(torch.allclose(covariance, covariance.T, atol=1e-6))
        # The variance is the same everywhere, whatever the lengthscale.
        self.assertTrue(torch.allclose(covariance.diagonal(), torch.tensor(1.7), rtol=1e-4))
        self.assertTrue(factor.isfinite().all())

    def test_loss(self):
        """The loss is the negative log density of the values, with the noise, per point."""
        gp = small_gp(self.scalar, 3)
        with torch.no_grad(), transport.model.gp.exact():
            gp.covar_module.base_kernel.lengthscale_matrix.coef.normal_()
            loss = gp.loss(self.TXY, self.Z)
            covariance = gp.forward(self.TXY).covariance_matrix
            noisy = covariance + gp.likelihood.noise * torch.eye(len(self.Z))
            normal = torch.distributions.MultivariateNormal(torch.zeros(len(self.Z)), noisy)
            expected = -normal.log_prob(self.Z) / len(self.Z)
        self.assertAlmostEqual(loss.item(), expected.item(), places=4)

    def test_gradients_on_a_center(self):
        """All gradients are finite when points at time zero lie exactly on centers."""
        gp = small_gp(self.scalar, 3)
        rows = torch.arange(9) * 10
        matrix = gp.covar_module.base_kernel.lengthscale_matrix
        matrix.centers.copy_(self.TXY[rows, 1:])
        with torch.no_grad():
            A = gp.flow.evaluate(self.TXY)[:, 1:]
        self.assertTrue(torch.equal(A[rows], matrix.centers))

        gp.loss(self.TXY, self.Z).backward()
        for name, parameter in gp.named_parameters():
            self.assertTrue(parameter.grad.isfinite().all(), name)
        self.assertGreater(matrix.coef.grad.abs().max().item(), 0)

    def test_singular_without_noise(self):
        """The loss is finite when only the noise makes the covariance invertible."""
        gp = small_gp(self.scalar, 3)
        # Taking every point twice makes the covariance without noise singular.
        TXY = torch.cat((self.TXY, self.TXY))
        Z = torch.cat((self.Z, self.Z))
        self.assertTrue(gp.loss(TXY, Z).isfinite().item())

    def test_optimizer_groups(self):
        """The fit trains the matrix in the covariance group, and every parameter once."""
        gp = small_gp(self.scalar, 3)
        start = gp.covar_module.base_kernel.lengthscale_matrix.coef.clone()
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
        matrix = kernel.lengthscale_matrix
        self.assertEqual(names[id(matrix.coef)], "covariance")
        self.assertEqual(names[id(kernel.raw_lengthscale)], "covariance")
        self.assertGreater((matrix.coef - start).abs().max().item(), 0)
        self.assertEqual(len(names), len(list(gp.parameters())))

    def test_units(self):
        """The lengthscales of space and time are in the units of the points."""
        gp = small_gp(self.scalar, 1)
        for value in gp.lengthscale_range:
            self.assertAlmostEqual(value, 3.0, places=4)
        self.assertAlmostEqual(gp.time_lengthscale, 3.0, places=4)


if __name__ == "__main__":
    unittest.main()

"""Tests of the batches of `fit_scalar`."""

import unittest

import torch

import transport
from transport.fit import _sobol_rows

def grid_points(grid):
    """Return points whose coordinates are their own indices (t, j, i) on the grid."""
    n_times, n_y, n_x = grid
    return transport.Points.from_grid(
        torch.arange(n_times, dtype=torch.float32),
        torch.arange(n_x, dtype=torch.float32),
        torch.arange(n_y, dtype=torch.float32),
    )


def small_fit(points, batch_size=60):
    """Fit a small GP to random values at `points` for two steps."""
    torch.manual_seed(0)
    scalar = transport.ScalarSample(points, torch.randn(len(points.TXY)), None)
    flow = transport.NeuralFlow(transport.Scaling(points), hidden=8, depth=2, n_blocks=2)
    gp = transport.TransportGP(
        flow,
        smoothness=1.5,
        mean=0.0,
        variance=1.0,
        lengthscale=3.0,
        time_lengthscale=3.0,
        noise_variance=0.1,
    )
    transport.fit_scalar(
        gp,
        scalar,
        batch_size=batch_size,
        max_steps=2,
        log_every=0,
    )


class SobolRowsTest(unittest.TestCase):
    """Check the rows that one batch takes."""

    def test_batch(self):
        """A batch has distinct rows on the grid, and the same pixels at every time."""
        grid = (5, 160, 160)
        n_times, n_y, n_x = grid
        rows = _sobol_rows(grid, 512, torch.Generator().manual_seed(3))

        # The rows are valid and distinct.
        self.assertGreaterEqual(rows.min().item(), 0)
        self.assertLess(rows.max().item(), n_times * n_y * n_x)
        self.assertEqual(len(rows.unique()), len(rows))

        # Pixels that two points share are taken once, so a batch can be a little short.
        n_pixels = len(rows) // n_times
        self.assertEqual(len(rows), n_times * n_pixels)
        self.assertLessEqual(n_pixels, 512)
        self.assertGreater(n_pixels, 480)

        # Each time has the same pixels, and the times are in order.
        by_time = rows.unflatten(0, (n_times, n_pixels))
        for time in range(n_times):
            self.assertTrue((by_time[time] // (n_y * n_x) == time).all())
            self.assertTrue(torch.equal(by_time[time] % (n_y * n_x), by_time[0]))

    def test_same_seed(self):
        """Two calls with the same generator seed give the same rows."""
        grid = (5, 160, 160)
        first = _sobol_rows(grid, 512, torch.Generator().manual_seed(3))
        second = _sobol_rows(grid, 512, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(first, second))

    def test_every_pixel_is_reached(self):
        """Over many draws every pixel is taken, those at the edges included."""
        grid = (2, 19, 23)
        generator = torch.Generator()
        taken = torch.zeros(2 * 19 * 23, dtype=torch.bool)
        for draw in range(500):
            taken[_sobol_rows(grid, 40, generator)] = True
        self.assertTrue(taken.all())

    def test_batches_change(self):
        """Two draws from one generator take different pixels."""
        generator = torch.Generator()
        first = _sobol_rows((5, 200, 200), 800, generator)
        second = _sobol_rows((5, 200, 200), 800, generator)
        self.assertFalse(torch.equal(first, second))


class FitSamplingTest(unittest.TestCase):
    """Check that `fit_scalar` runs on its batches."""

    def test_fit_runs(self):
        """A scalar on a grid is fit."""
        small_fit(grid_points((3, 10, 12)))


if __name__ == "__main__":
    unittest.main()

"""Tests of the stratified batches of `fit_scalar`."""

import math
import unittest

import torch

import transport
from transport.fit import _stratified_rows

# Grids (n_times, n_y, n_x) with a batch size. The last batch takes every point.
CASES = [
    ((5, 200, 200), 4000),
    ((4, 97, 121), 1001),
    ((5, 50, 50), 4000),
    ((3, 10, 12), 360),
]


def grid_points(grid):
    """Return points whose coordinates are their own indices (t, j, i) on the grid."""
    n_times, n_y, n_x = grid
    return transport.Points.from_grid(
        torch.arange(n_times, dtype=torch.float32),
        torch.arange(n_x, dtype=torch.float32),
        torch.arange(n_y, dtype=torch.float32),
    )


def small_fit(points, sampling, batch_size=60):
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
        sampling=sampling,
        max_steps=2,
        log_every=0,
    )


class StratifiedRowsTest(unittest.TestCase):
    """Check the rows that one stratified batch takes."""

    def test_batches(self):
        """A batch has the exact size, and the same pixels, from different cells, each time."""
        for grid, batch_size in CASES:
            with self.subTest(grid=grid):
                n_times, n_y, n_x = grid
                n_pixels = batch_size // n_times
                points = grid_points(grid)
                rows = _stratified_rows(grid, n_pixels, torch.Generator())
                self.assertEqual(len(rows), n_times * (batch_size // n_times))

                # The rows are valid and distinct.
                self.assertGreaterEqual(rows.min().item(), 0)
                self.assertLess(rows.max().item(), len(points.TXY))
                self.assertEqual(len(rows.unique()), len(rows))

                # Reading the coordinates back also checks the order of the rows.
                TXY = points.TXY[rows].unflatten(0, (n_times, n_pixels))
                for time in range(n_times):
                    self.assertTrue((TXY[time, :, 0] == time).all())
                    self.assertTrue(torch.equal(TXY[time, :, 1:], TXY[0, :, 1:]))

                # No cell gives two pixels, and few cells give none.
                cells_y = math.ceil(math.sqrt(n_pixels * n_y / n_x))
                cells_x = math.ceil(n_pixels / cells_y)
                edges_y = torch.arange(cells_y + 1) * n_y // cells_y
                edges_x = torch.arange(cells_x + 1) * n_x // cells_x
                x = TXY[0, :, 1].long().contiguous()
                y = TXY[0, :, 2].long().contiguous()
                x_cell = torch.bucketize(x, edges_x, right=True) - 1
                y_cell = torch.bucketize(y, edges_y, right=True) - 1
                cells = y_cell * cells_x + x_cell
                self.assertEqual(len(cells.unique()), n_pixels)
                self.assertLess(cells_y * cells_x - n_pixels, cells_y)

    def test_every_pixel_is_reached(self):
        """Over many draws every pixel is taken, those at the edges included."""
        grid = (2, 19, 23)
        generator = torch.Generator()
        taken = torch.zeros(2 * 19 * 23, dtype=torch.bool)
        for draw in range(500):
            taken[_stratified_rows(grid, 40, generator)] = True
        self.assertTrue(taken.all())

    def test_batches_change(self):
        """Two draws from one generator take different pixels."""
        generator = torch.Generator()
        first = _stratified_rows((5, 200, 200), 800, generator)
        second = _stratified_rows((5, 200, 200), 800, generator)
        self.assertFalse(torch.equal(first, second))


class FitSamplingTest(unittest.TestCase):
    """Check the `sampling` argument of `fit_scalar`."""

    def test_fit_runs(self):
        """Both kinds of sampling fit a scalar on a grid."""
        for sampling in ("random", "stratified"):
            with self.subTest(sampling=sampling):
                small_fit(grid_points((3, 10, 12)), sampling)

    def test_no_grid(self):
        """Stratified sampling of points without a grid raises an error."""
        points = grid_points((3, 10, 12))
        scattered = points.replace(points.TXY, grid=None)
        with self.assertRaisesRegex(ValueError, "regular grid"):
            small_fit(scattered, "stratified")

    def test_batch_too_small(self):
        """A stratified batch with less than one point per time raises an error."""
        with self.assertRaisesRegex(ValueError, "at least 3 points"):
            small_fit(grid_points((3, 10, 12)), "stratified", batch_size=2)

    def test_unknown_sampling(self):
        """An unknown name raises an error."""
        with self.assertRaisesRegex(ValueError, "sampling"):
            small_fit(grid_points((3, 10, 12)), "even")


if __name__ == "__main__":
    unittest.main()

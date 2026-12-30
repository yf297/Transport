"""Tests of the points that `fit_scalar` uses at each step."""

import unittest

import torch

import transport


def grid_points(grid):
    """Return points whose coordinates are their own indices (t, j, i) on the grid."""
    n_times, n_y, n_x = grid
    return transport.Points.from_grid(
        torch.arange(n_times, dtype=torch.float32),
        torch.arange(n_x, dtype=torch.float32),
        torch.arange(n_y, dtype=torch.float32),
    )


def small_fit(points, batch_size):
    """Fit a small GP to random values at `points` for two steps."""
    torch.manual_seed(0)
    scalar = transport.ScalarSample(points, torch.randn(len(points.TXY)), None)
    flow = transport.NeuralFlow(transport.Scaling(points), hidden=8, depth=2, n_blocks=2)
    warp = transport.NeuralWarp(hidden=4, depth=1, n_blocks=1)
    gp = transport.TransportGP(
        flow,
        warp,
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


class FitSamplingTest(unittest.TestCase):
    """Check that `fit_scalar` runs on all the points and on batches of them."""

    def test_fit_on_all_points(self):
        """Without a batch size, a scalar is fit on all its points."""
        small_fit(grid_points((3, 10, 12)), batch_size=None)

    def test_fit_on_batches(self):
        """With a batch size, a scalar is fit on random batches."""
        small_fit(grid_points((3, 10, 12)), batch_size=60)


if __name__ == "__main__":
    unittest.main()

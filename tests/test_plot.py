"""Tests of the plots, on synthetic samples without a map."""

import datetime
import unittest

import matplotlib
import matplotlib.pyplot as plt
import torch

import transport
from transport import plot
from transport.samples import Points

# No window opens for a figure.
matplotlib.use("Agg")


def grid_points(origin=None):
    """Return a grid of 3 times, 12 rows and 16 columns, an hour and a unit apart."""
    return Points.from_grid(
        3600 * torch.arange(3, dtype=torch.float32),
        torch.arange(16, dtype=torch.float32),
        torch.arange(12, dtype=torch.float32),
        time_units="s",
        origin=origin,
    )


def random_velocity(points, seed):
    """Return a random velocity sample at `points`."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(len(points.TXY), 2, generator=generator)
    return transport.VelocitySample(points, values, "m/s")


class TimeLabelTest(unittest.TestCase):
    """Check the text for a time."""

    def test_labels(self):
        """Points with an origin give the clock time, and the others the hour."""
        origin = datetime.datetime(2024, 9, 18, 22, 30)
        self.assertEqual(grid_points(origin).time_label(7200.0), "00:30 UTC")
        self.assertEqual(grid_points().time_label(7200.0), "hour 2")


class PanelsTest(unittest.TestCase):
    """Check the panels of a scalar and of a velocity."""

    def setUp(self):
        """Make a scalar and two velocities at the same points, and a figure of two panels."""
        self.points = grid_points()
        generator = torch.Generator().manual_seed(0)
        values = torch.randn(len(self.points.TXY), generator=generator)
        self.scalar = transport.ScalarSample(self.points, values, "K")
        self.first = random_velocity(self.points, 1)
        self.second = random_velocity(self.points, 2)
        self.extent = plot.map_extent(self.scalar)
        self.fig, self.axes = plt.subplots(1, 2)

    def tearDown(self):
        """Close the figure."""
        plt.close(self.fig)

    def test_scalar_colors(self):
        """A scalar is an image in the colors of its scale, which leaves out the extremes."""
        scale = plot.color_scale(self.scalar)
        low = torch.quantile(self.scalar.values, 0.005).item()
        high = torch.quantile(self.scalar.values, 0.995).item()
        self.assertAlmostEqual(scale.norm.vmin, low, places=4)
        self.assertAlmostEqual(scale.norm.vmax, high, places=4)
        image = plot.draw_scalar(self.axes[0], self.scalar, 0.0, self.extent, scale)
        self.assertIs(image.norm, scale.norm)

    def test_arrows_share_places_and_scale(self):
        """Two velocities at the same points get arrows at the same places, on one scale."""
        first = plot.draw_velocity(self.axes[0], self.first, 0.0, self.extent, plot.ARROW_COLOR)
        second = plot.draw_velocity(self.axes[1], self.second, 0.0, self.extent, "orange")
        # A frame has 192 points, more than the arrows drawn.
        self.assertEqual(first.N, 150)
        self.assertEqual(first.X.tolist(), second.X.tolist())
        self.assertEqual(first.Y.tolist(), second.Y.tolist())
        self.assertEqual(first.scale, second.scale)


if __name__ == "__main__":
    unittest.main()

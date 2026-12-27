"""Tests of the plots, on synthetic samples without a map."""

import datetime
import unittest

import matplotlib
import torch

import transport
from transport.samples import Points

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


class SamplesTest(unittest.TestCase):
    """Check the figures of `samples` and `video`."""

    def setUp(self):
        """Make two scalars in the same units, one in other units, and a velocity."""
        self.points = grid_points()
        generator = torch.Generator().manual_seed(0)
        values = torch.randn(len(self.points.TXY), generator=generator)
        self.first = transport.ScalarSample(self.points, values, "K")
        self.second = transport.ScalarSample(self.points, values + 5, "K")
        self.other = transport.ScalarSample(self.points, 100 * values, "km")
        self.velocity = random_velocity(self.points, 1)

    def test_style_stays_inside(self):
        """The figure has the print sizes, and the global settings do not change."""
        before = dict(matplotlib.rcParams)
        fig = transport.plot.samples(self.first, self.velocity)
        self.assertEqual(dict(matplotlib.rcParams), before)
        self.assertEqual(fig.get_size_inches().tolist(), [4.2, 3.8])
        fig.canvas.draw()
        ax = fig.axes[0]
        self.assertEqual(ax.xaxis.label.get_fontsize(), 7.5)
        for label in ax.get_xticklabels():
            self.assertEqual(label.get_fontsize(), 6.5)

    def test_shared_scales(self):
        """Scalars in the same units share one color scale and one color bar."""
        fig = transport.plot.samples(self.first, self.second, self.other, times=0)
        images = []
        for ax in fig.axes[:3]:
            images.append(ax.collections[0])
        pooled = torch.cat((self.first.values, self.second.values))
        low = torch.quantile(pooled, 0.005).item()
        high = torch.quantile(pooled, 0.995).item()
        for image in images[:2]:
            self.assertAlmostEqual(image.norm.vmin, low, places=4)
            self.assertAlmostEqual(image.norm.vmax, high, places=4)
        self.assertGreater(images[2].norm.vmax, 100)
        # Three maps, and one color bar for each of the two units.
        self.assertEqual(len(fig.axes), 5)

    def test_video_frames(self):
        """A video has a frame for every time, each with its own title and arrows."""
        animation = transport.plot.video(self.velocity)
        frames = animation._framedata
        self.assertEqual(len(frames), 3)
        owned = []
        for frame in frames:
            self.assertEqual(len(frame), 2)
            owned.extend(frame)
        self.assertEqual(len(owned), len(set(owned)))


if __name__ == "__main__":
    unittest.main()

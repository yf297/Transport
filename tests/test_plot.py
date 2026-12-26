"""Tests of the plots, on synthetic samples without a map."""

import datetime
import math
import unittest

import matplotlib
import matplotlib.quiver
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


def scale_keys(fig):
    """Return the scale arrows of a figure."""
    keys = []
    for ax in fig.axes:
        for child in ax.get_children():
            if isinstance(child, matplotlib.quiver.QuiverKey):
                keys.append(child)
    return keys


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

    def test_streamlines(self):
        """Streamlines replace the arrows of a gridded velocity only, with one color bar."""
        scattered = Points(self.points.TXY, time_units="s")
        loose = transport.VelocitySample(scattered, self.velocity.values, "m/s")
        fig = transport.plot.samples(self.velocity, loose, times=0, streamlines=True)
        gridded_ax, loose_ax, colorbar_ax = fig.axes
        self.assertGreater(len(gridded_ax.patches), 0)
        self.assertEqual(len(loose_ax.patches), 0)
        self.assertEqual(colorbar_ax.get_ylabel(), "m/s")
        # Only the arrow panel has a scale arrow.
        self.assertEqual(len(scale_keys(fig)), 1)

        fig = transport.plot.samples(self.velocity, times=0)
        self.assertEqual(len(fig.axes), 1)
        self.assertEqual(len(fig.axes[0].patches), 0)

        fig = transport.plot.samples(self.velocity, times=0, streamlines=True)
        self.assertEqual(len(scale_keys(fig)), 0)

    def test_scale_arrow(self):
        """Every arrow panel has a scale arrow in its title line, right of the title."""
        for times in (0, (0, -1)):
            with self.subTest(times=times):
                fig = transport.plot.samples(
                    self.first,
                    self.velocity,
                    times=times,
                    titles=["Scalar", "Velocity"],
                )
                keys = scale_keys(fig)
                panels = 1
                if times != 0:
                    panels = len(times)
                self.assertEqual(len(keys), panels)
                # The figure is drawn again here, outside the style of the plot.
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                for key in keys:
                    self.assertEqual(key.angle, 0)
                    self.assertTrue(key.text.get_text().endswith(" m/s"))
                    panel = key.axes.get_window_extent(renderer)
                    label = key.text.get_window_extent(renderer)
                    # The outline of the arrow is given from the place of the key.
                    place = key.get_transform().transform((key.X, key.Y))
                    outline = key.Q.get_transform().transform(key.verts[0])
                    arrow_left = place[0] + outline[:, 0].min()
                    arrow_right = place[0] + outline[:, 0].max()
                    title = key.axes.texts[0].get_window_extent(renderer)
                    # The label is above the panel and right of the title, and the arrow
                    # is right of the label and ends at the edge of the panel.
                    self.assertGreater((label.y0 + label.y1) / 2, panel.y1)
                    self.assertGreater(label.x0, title.x1)
                    self.assertGreater(arrow_left, label.x1)
                    self.assertAlmostEqual(arrow_right, panel.x1, delta=1.0)

    def test_video_frames(self):
        """Every frame of a video holds its own lines and arrowheads, and no others."""
        animation = transport.plot.video(self.velocity, streamlines=True)
        frames = animation._framedata
        self.assertEqual(len(frames), 3)
        ax = frames[0][0].axes
        owned = []
        for frame in frames:
            # A title, the lines, and at least one arrowhead.
            self.assertGreater(len(frame), 2)
            owned.extend(frame)
        self.assertEqual(len(owned), len(set(owned)))
        for patch in ax.patches:
            self.assertIn(patch, owned)

        # With arrows, every frame holds a title, its arrows and their scale arrow.
        animation = transport.plot.video(self.velocity)
        for frame in animation._framedata:
            self.assertEqual(len(frame), 3)
            self.assertIsInstance(frame[2], matplotlib.quiver.QuiverKey)


class ErrorsTest(unittest.TestCase):
    """Check the numbers that `errors` draws."""

    def test_nrmse(self):
        """The blocks and the tiles hold the NRMSE written out point by point."""
        points = grid_points()
        reference = random_velocity(points, 0)
        estimate = random_velocity(points, 1)
        # The second estimate has no first time, and one point that is not finite.
        later = estimate.frames((1, 2))
        later.values[5] = float("nan")
        fig = transport.plot.errors(reference, estimate, later, names=["all", "later"])
        blocks_ax = fig.axes[0]
        blocks = blocks_ax.collections[0].get_array().reshape(2, 3)
        written = []
        for text in blocks_ax.texts:
            written.append(text.get_text())
        self.assertEqual(len(written), 5)
        self.assertTrue(math.isnan(blocks[1, 0]))

        T, X, Y = points.TXY.T.tolist()
        truth = reference.values.tolist()
        guess = estimate.values.tolist()
        for frame in range(3):
            numerator = 0.0
            denominator = 0.0
            for row in range(len(T)):
                if T[row] != 3600 * frame:
                    continue
                numerator += (guess[row][0] - truth[row][0]) ** 2
                numerator += (guess[row][1] - truth[row][1]) ** 2
                denominator += truth[row][0] ** 2 + truth[row][1] ** 2
            expected = math.sqrt(numerator / denominator)
            self.assertAlmostEqual(blocks[0, frame], expected, places=5)
            self.assertEqual(written[frame], f"{expected:.2f}")

        # The tile in the lower-left corner: x below 15 / 8 and y below 11 / 8, at all times.
        numerator = 0.0
        denominator = 0.0
        for row in range(len(T)):
            if X[row] < 15 / 8 and Y[row] < 11 / 8:
                numerator += (guess[row][0] - truth[row][0]) ** 2
                numerator += (guess[row][1] - truth[row][1]) ** 2
                denominator += truth[row][0] ** 2 + truth[row][1] ** 2
        # The axes are the blocks, their color bar, and then the maps.
        tiles = fig.axes[2].collections[0].get_array().reshape(8, 8)
        self.assertAlmostEqual(tiles[0, 0], math.sqrt(numerator / denominator), places=5)


if __name__ == "__main__":
    unittest.main()

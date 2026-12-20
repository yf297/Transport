"""Fixed neighbors of every point, for the Vecchia approximation of the likelihood."""

import math

import numpy as np
import scipy.spatial
import torch

from .units import KM

# The search for earlier points starts with this many and then doubles.
_FIRST_BLOCK = 64
# It looks at this many times more points than it needs, since some are not earlier.
_CANDIDATE_FACTOR = 5


def _nearest_earlier(XY, count):
    """Return the `count` nearest earlier rows of each row of `XY`, and which are real."""
    neighbors = np.zeros((len(XY), count), dtype=np.int64)
    present = np.zeros((len(XY), count), dtype=bool)
    start = 0
    end = min(_FIRST_BLOCK, len(XY))
    while start < len(XY):
        # At least half of the rows in the tree come before any row after the first block.
        tree = scipy.spatial.cKDTree(XY[:end])
        n_candidates = end
        if start > 0:
            n_candidates = min(_CANDIDATE_FACTOR * count, end)
        candidates = tree.query(XY[start:end], k=np.arange(1, n_candidates + 1))[1]
        earlier = candidates < np.arange(start, end)[:, None]
        # A stable sort puts the earlier rows first and keeps the nearest of them in front.
        first = np.argsort(~earlier, axis=1, kind="stable")[:, :count]
        width = first.shape[1]
        neighbors[start:end, :width] = np.take_along_axis(candidates, first, axis=1)
        present[start:end, :width] = np.take_along_axis(earlier, first, axis=1)
        start = end
        end = min(2 * end, len(XY))
    return neighbors, present


def _nearest_within(XY, others, radius, count):
    """Return up to `count` rows of `others` within `radius` of each `XY`, and which are real.

    `others` must be in random order. When a circle holds more than `count` of them, only
    the first ones are used, so that the neighbors still spread over the whole circle.
    """
    # Slightly more than the radius, so that points exactly on the circle are included.
    reach = 1.00001 * radius
    tree = scipy.spatial.cKDTree(others)
    largest = tree.query_ball_point(XY, reach, return_length=True).max()
    if largest > count:
        kept = math.ceil(len(others) * count / largest)
        tree = scipy.spatial.cKDTree(others[:kept])
    distances, neighbors = tree.query(
        XY,
        k=np.arange(1, count + 1),
        distance_upper_bound=reach,
    )
    present = np.isfinite(distances)
    neighbors[~present] = 0
    return neighbors, present


class Neighbors:
    """The points that each point is predicted from in a Vecchia likelihood.

    Each point gets up to `n_previous` points of the previous time within `radius`,
    spread over the whole circle, and up to `n_same` nearest points of its own time that
    come before it in a random order. `radius` is in the length units of the points. It
    should cover the distance that the fastest wind moves between two times, since the
    likelihood cannot see motion beyond it.

    The neighbors are found from the Eulerian positions, so they do not depend on the
    flow. `rows (N, m)` holds the row of each neighbor. Points with fewer than m
    neighbors are padded, and `present (N, m)` marks the real ones.
    """

    def __init__(self, points, radius, n_previous=100, n_same=20):
        self.points = points
        self.radius = radius
        generator = torch.Generator()
        generator.manual_seed(0)
        # A random order spreads the earlier points of a time evenly around each point.
        order = torch.randperm(len(points.T), generator=generator).numpy()
        T = points.T.numpy()
        XY = points.XY.numpy()

        rows = np.zeros((len(T), n_previous + n_same), dtype=np.int64)
        present = np.zeros((len(T), n_previous + n_same), dtype=bool)
        previous = None
        for time in np.unique(T):
            current = np.flatnonzero(T == time)
            current = current[np.argsort(order[current])]
            neighbors, real = _nearest_earlier(XY[current], n_same)
            rows[current, :n_same] = current[neighbors]
            present[current, :n_same] = real
            if previous is not None:
                neighbors, real = _nearest_within(XY[current], XY[previous], radius, n_previous)
                rows[current, n_same:] = previous[neighbors]
                present[current, n_same:] = real
            previous = current

        # Columns that are padding for every point are dropped.
        used = present.any(axis=0)
        self.rows = torch.from_numpy(rows[:, used])
        self.present = torch.from_numpy(present[:, used])

    def check(self, points):
        """Raise an error unless these are the neighbors of `points`."""
        if not torch.equal(self.points.TXY, points.TXY):
            raise ValueError("The neighbors were built for other points than the scalar's.")

    def summary(self):
        """Print the number of points and the typical number of neighbors at each time."""
        T = self.points.T
        same_time = T[self.rows] == T[:, None]
        n_same = (self.present & same_time).sum(dim=1)
        n_previous = (self.present & ~same_time).sum(dim=1)
        radius = f"{self.radius:g}"
        if self.points.length_units == "m":
            radius = f"{self.radius / KM:g} km"

        print(f"Points: {len(T)}")
        print(f"Radius: {radius}")
        print("Median neighbors per point:")
        times = T.unique().tolist()
        # The time column is as wide as its labels, so that the columns line up.
        width = len(self.points.time_label(times[-1]))
        print(f"  {'time':<{width}} | points | same time | previous time")
        for time in times:
            inside = T == time
            label = self.points.time_label(time)
            count = inside.sum().item()
            same = n_same[inside].median().item()
            previous = n_previous[inside].median().item()
            print(f"  {label:<{width}} | {count:>6} | {same:>9} | {previous:>13}")

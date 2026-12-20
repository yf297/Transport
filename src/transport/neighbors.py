"""Fixed neighbors of every point, for the Vecchia approximation of the likelihood."""

import math

import numpy as np
import scipy.spatial
import torch

from .units import KM

# The points of a time are split into this many groups, which draw their own neighbors.
_N_GROUPS = 50


def _random_within(XY, others, radius, count, only_earlier, generator):
    """Return up to `count` rows of `others` within `radius` of each `XY`, and which are real.

    When a circle holds more than `count` of them, they are thinned at random, so that the
    neighbors still spread over the whole circle. `XY` must be in random order. It is split
    into groups, and each group thins `others` in its own way. Almost all of `others` then
    are neighbors of some point, and nearby points mostly have different neighbors.

    With `only_earlier`, `others` must be `XY` itself, and a row only gets rows before it.
    """
    neighbors = np.zeros((len(XY), count), dtype=np.int64)
    real = np.zeros((len(XY), count), dtype=bool)
    if count == 0:
        return neighbors, real

    # Slightly more than the radius, so that points exactly on the circle are included.
    reach = 1.00001 * radius
    tree = scipy.spatial.cKDTree(others)
    largest = tree.query_ball_point(XY, reach, return_length=True).max()
    n_kept = len(others)
    if largest > count:
        n_kept = math.ceil(len(others) * count / largest)

    group_size = math.ceil(len(XY) / _N_GROUPS)
    for start in range(0, len(XY), group_size):
        end = min(start + group_size, len(XY))
        n_candidates = len(others)
        if only_earlier:
            n_candidates = end
        kept = torch.randperm(n_candidates, generator=generator)[:n_kept].numpy()
        tree = scipy.spatial.cKDTree(others[kept])
        distances, nearest = tree.query(
            XY[start:end],
            k=np.arange(1, count + 1),
            distance_upper_bound=reach,
        )
        found = np.isfinite(distances)
        nearest[~found] = 0
        rows = kept[nearest]
        if only_earlier:
            # The candidates include the group itself, where some rows come later.
            found = found & (rows < np.arange(start, end)[:, None])
        neighbors[start:end] = rows
        real[start:end] = found
    return neighbors, real


class Neighbors:
    """The points that each point is predicted from in a Vecchia likelihood.

    Each point gets two kinds of neighbors, both drawn at random within a radius:

    - Present: up to `n_present` points of its own time within `present_radius`, among
      those that come before it in a random order.
    - Past: up to `n_past` points of the previous time within `past_radius`.

    The radii are in the length units of the points. `past_radius` should cover the
    distance that the fastest wind moves between two times, since the likelihood cannot
    see motion beyond it. Present points that are very close predict a point so well that
    the past hardly matters, and the flow then no longer follows the motion.

    The neighbors are found from the Eulerian positions, so they do not depend on the
    flow. `rows (N, m)` holds the row of each neighbor. Points with fewer than m
    neighbors are padded, and `real (N, m)` marks the ones that are not padding.
    """

    def __init__(self, points, present_radius, past_radius, n_present=20, n_past=100):
        self.points = points
        self.present_radius = present_radius
        self.past_radius = past_radius
        generator = torch.Generator()
        generator.manual_seed(0)
        order = torch.randperm(len(points.T), generator=generator).numpy()
        T = points.T.numpy()
        XY = points.XY.numpy()

        rows = np.zeros((len(T), n_present + n_past), dtype=np.int64)
        real = np.zeros((len(T), n_present + n_past), dtype=bool)
        past = None
        for time in np.unique(T):
            present = np.flatnonzero(T == time)
            present = present[np.argsort(order[present])]
            neighbors, found = _random_within(
                XY[present],
                XY[present],
                present_radius,
                n_present,
                only_earlier=True,
                generator=generator,
            )
            rows[present, :n_present] = present[neighbors]
            real[present, :n_present] = found
            if past is not None:
                neighbors, found = _random_within(
                    XY[present],
                    XY[past],
                    past_radius,
                    n_past,
                    only_earlier=False,
                    generator=generator,
                )
                rows[present, n_present:] = past[neighbors]
                real[present, n_present:] = found
            past = present

        # Columns that are padding for every point are dropped.
        used = real.any(axis=0)
        self.rows = torch.from_numpy(rows[:, used])
        self.real = torch.from_numpy(real[:, used])

    def check(self, points):
        """Raise an error unless these are the neighbors of `points`."""
        if not torch.equal(self.points.TXY, points.TXY):
            raise ValueError("The neighbors were built for other points than the scalar's.")

    def _radius_label(self, radius):
        """Return the text for a radius, in kilometers when the points are in meters."""
        if self.points.length_units == "m":
            return f"{radius / KM:g} km"
        return f"{radius:g}"

    def summary(self):
        """Print the number of points and the typical number of neighbors at each time."""
        T = self.points.T
        same_time = T[self.rows] == T[:, None]
        n_present = (self.real & same_time).sum(dim=1)
        n_past = (self.real & ~same_time).sum(dim=1)

        print(f"Points: {len(T)}")
        print(f"Present radius: {self._radius_label(self.present_radius)}")
        print(f"Past radius: {self._radius_label(self.past_radius)}")
        print("Median neighbors per point:")
        times = T.unique().tolist()
        # The time column is as wide as its labels, so that the columns line up.
        width = len(self.points.time_label(times[-1]))
        print(f"  {'time':<{width}} | points | present | past")
        for time in times:
            inside = T == time
            label = self.points.time_label(time)
            count = inside.sum().item()
            present = n_present[inside].median().item()
            past = n_past[inside].median().item()
            print(f"  {label:<{width}} | {count:>6} | {present:>7} | {past:>4}")

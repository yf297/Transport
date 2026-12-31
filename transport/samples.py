"""Points and the values sampled at them, in the units of the data."""

import datetime

import torch

from .units import HOUR


class Points:
    """Rows of (time, x, y), kept as `TXY (N, 3)` in float32 on the CPU.

    `time_units` and `length_units` are text such as "s" and "m", `proj` is the map
    projection and `origin` the UTC time of time zero. Each is None when there is none, as
    for synthetic data. A regular grid has `grid` (n_times, n_y, n_x), with x varying
    fastest.
    """

    def __init__(
        self,
        TXY,
        time_units=None,
        length_units=None,
        proj=None,
        grid=None,
        origin=None,
    ):
        self.TXY = TXY
        self.time_units = time_units
        self.length_units = length_units
        self.proj = proj
        self.grid = grid
        self.origin = origin

    @classmethod
    def from_grid(
        cls,
        T,
        x,
        y,
        time_units=None,
        length_units=None,
        proj=None,
        origin=None,
    ):
        """Build the regular grid of every time in `T` with every (x, y) pair."""
        grid_T, grid_y, grid_x = torch.meshgrid(T, y, x, indexing="ij")
        TXY = torch.stack((grid_T, grid_x, grid_y), dim=-1).flatten(0, 2)
        return cls(
            TXY,
            time_units=time_units,
            length_units=length_units,
            proj=proj,
            grid=(len(T), len(y), len(x)),
            origin=origin,
        )

    @property
    def T(self):
        """The times `(N,)`."""
        return self.TXY[:, 0]

    @property
    def XY(self):
        """The positions `(N, 2)`."""
        return self.TXY[:, 1:]

    @property
    def velocity_units(self):
        """The units of a velocity at these points, or None for synthetic data."""
        if self.length_units is None or self.time_units is None:
            return None
        return f"{self.length_units}/{self.time_units}"

    def replace(self, TXY, grid):
        """Return points at `TXY` that keep these points' units, projection and origin."""
        return Points(
            TXY,
            time_units=self.time_units,
            length_units=self.length_units,
            proj=self.proj,
            grid=grid,
            origin=self.origin,
        )

    def rows_of(self, points):
        """Return the row of each of `points`, matched by exact coordinates."""
        rows_by_coordinate = {}
        for row, coordinate in enumerate(self.TXY.tolist()):
            rows_by_coordinate[tuple(coordinate)] = row

        rows = []
        for coordinate in points.TXY.tolist():
            rows.append(rows_by_coordinate[tuple(coordinate)])
        return torch.tensor(rows, dtype=torch.long)

    def nearest_rows(self, points):
        """Return the row of the grid point nearest to each of `points`, at its time.

        These points must be on a grid, and each of `points` at one of their times.
        """
        n_times, n_y, n_x = self.grid
        TXY = self.TXY.unflatten(0, self.grid)
        x = TXY[0, 0, :, 1]
        y = TXY[0, :, 0, 2]
        times = self.T.unique()
        frame = (points.T[:, None] - times[None, :]).abs().argmin(dim=1)
        column = ((points.XY[:, 0] - x[0]) / (x[1] - x[0])).round().long().clamp(0, n_x - 1)
        row = ((points.XY[:, 1] - y[0]) / (y[1] - y[0])).round().long().clamp(0, n_y - 1)
        return (frame * n_y + row) * n_x + column

    def in_frames(self, times):
        """Return the mask `(N,)` of the chosen frames, numbered as in `frames`."""
        if isinstance(times, int):
            times = (times,)
        chosen = self.T.unique()[list(times)]
        return torch.isin(self.T, chosen)

    def frames(self, times):
        """Keep the chosen frames, in time order.

        `times` is one frame number or several, where 0 is the first time and -1 the last.
        """
        inside = self.in_frames(times)
        TXY = self.TXY[inside]
        grid = None
        if self.grid is not None:
            grid = (len(TXY[:, 0].unique()), self.grid[1], self.grid[2])
        return self.replace(TXY, grid)

    def grid_subsample(self, factor):
        """Keep every `factor`-th grid point along x and y."""
        TXY = self.TXY.unflatten(0, self.grid)[:, ::factor, ::factor]
        grid = tuple(TXY.shape[:3])
        return self.replace(TXY.flatten(0, 2), grid)

    def time_label(self, time):
        """Return the text for `time`: the UTC clock time, the hour, or the bare number."""
        if self.origin is not None:
            # Rounding absorbs the float32 error in the seconds.
            moment = self.origin + datetime.timedelta(seconds=round(time))
            return moment.strftime("%H:%M UTC")
        if self.time_units == "s":
            return f"hour {round(time / HOUR, 2):g}"
        return f"t = {time:g}"


class Sample:
    """Values at points, with `values[i]` at `points.TXY[i]`.

    `units` is text such as "K" or "m/s", or None for synthetic data.
    """

    def __init__(self, points, values, units):
        self.points = points
        self.values = values
        self.units = units

    def __sub__(self, other):
        """Subtract the other sample's values at this sample's points."""
        difference = self.values - other.at(self.points).values
        return self.replace(self.points, difference)

    def replace(self, points, values):
        """Return a sample of the same kind and units with other points and values."""
        return type(self)(points, values, self.units)

    def at(self, points):
        """Select the values at `points`, which must all be points of this sample."""
        if points is self.points:
            return self
        rows = self.points.rows_of(points)
        return self.replace(points, self.values[rows])

    def nearest(self, points):
        """Return the values at the grid points nearest to `points`, as a sample at `points`."""
        rows = self.points.nearest_rows(points)
        return self.replace(points, self.values[rows])

    def frames(self, times):
        """Keep the chosen frames, numbered as in `Points.frames`."""
        inside = self.points.in_frames(times)
        return self.replace(self.points.frames(times), self.values[inside])

    def grid_subsample(self, factor):
        """Keep every `factor`-th grid point along x and y."""
        points = self.points.grid_subsample(factor)
        values = self.values.unflatten(0, self.points.grid)[:, ::factor, ::factor]
        return self.replace(points, values.flatten(0, 2))


class ScalarSample(Sample):
    """A scalar sampled at points, with values `(N,)`."""

    def mean(self):
        """Return the mean over all points."""
        return self.values.mean().item()

    def variance(self):
        """Return the variance over all points, in squared units."""
        return self.values.var().item()

    def rms(self):
        """Return the root mean square over all points."""
        return self.values.square().mean().sqrt().item()


class VelocitySample(Sample):
    """A velocity sampled at points, with values `UV (N, 2)`."""

    def speed(self):
        """Return the speed as a scalar sample."""
        return ScalarSample(self.points, self.values.norm(dim=-1), self.units)

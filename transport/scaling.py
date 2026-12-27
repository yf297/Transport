"""Conversion from the units of the points to the model units of the networks."""

import torch


class Scaling:
    """Convert points to model units, with the scale fixed by one set of points.

    Time maps to [0, 1] and the longer side to [-1, 1], with the middle of the region at
    the origin. `time_scale`, `length_scale` and `speed_scale` are one model unit in the
    units of the points, and `sides` is the (x, y) size of the region in model units.
    """

    def __init__(self, points):
        lower = points.TXY.amin(dim=0)
        upper = points.TXY.amax(dim=0)
        span = upper - lower
        self.time_units = points.time_units
        self.length_units = points.length_units
        self.start = lower[0].item()
        self.center = lower[1:] + span[1:] / 2
        self.time_scale = span[0].item()
        # x and y share one scale, so directions are kept.
        self.length_scale = span[1:].max().item() / 2
        self.sides = span[1:] / self.length_scale
        self.speed_scale = self.length_scale / self.time_scale

    def to_model(self, points):
        """Return the `TXY (N, 3)` of `points` in model units."""
        T = (points.T - self.start) / self.time_scale
        XY = (points.XY - self.center) / self.length_scale
        return torch.cat((T[:, None], XY), dim=-1)

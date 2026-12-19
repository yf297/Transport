"""Conversion between the units of the points and the model units of the networks."""

import torch


class Scaling:
    """Convert to model units, with the scale fixed by one set of points.

    Time maps to [0, 1] and the longer horizontal side maps to [-1, 1]. One model unit is
    `time_scale`, `length_scale` and `speed_scale` in the units of the points.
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
        # x and y share one factor, so directions are kept.
        self.length_scale = span[1:].max().item() / 2
        self.speed_scale = self.length_scale / self.time_scale

    def to_model(self, points):
        """Return the `TXY (N, 3)` of `points` in model units."""
        same_time = points.time_units == self.time_units
        same_length = points.length_units == self.length_units
        if not (same_time and same_length):
            raise ValueError("The points are not in the units of the scaling.")
        T = (points.T - self.start) / self.time_scale
        XY = (points.XY - self.center) / self.length_scale
        return torch.cat((T[:, None], XY), dim=-1)

    def positions(self, XY):
        """Return model positions `XY (N, 2)` in the units of the points."""
        return XY * self.length_scale + self.center

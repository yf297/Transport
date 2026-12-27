"""Conversion between the units of the points and the model units of the networks."""

import torch


class Scaling:
    """Convert to model units, with the scale fixed by one set of points.

    The longer horizontal side maps to [-1, 1]. Model time is zero at `time_zero`, which
    is `time_origin` of the way through the times of the points: 0 is the first time, 0.5
    the middle and 1 the last. The time farthest from it maps to 1 or -1, so time maps to
    [0, 1] for 0 and to [-1, 1] for 0.5. One model unit is `time_scale`, `length_scale`
    and `speed_scale` in the units of the points. The region of the points is `sides`
    (x, y) wide in model units, with its middle at the origin.
    """

    def __init__(self, points, time_origin=0.0):
        lower = points.TXY.amin(dim=0)
        upper = points.TXY.amax(dim=0)
        span = upper - lower
        self.time_units = points.time_units
        self.length_units = points.length_units
        self.time_zero = lower[0].item() + time_origin * span[0].item()
        self.center = lower[1:] + span[1:] / 2
        # The longer of the two parts of the period, before and after `time_zero`.
        self.time_scale = max(time_origin, 1 - time_origin) * span[0].item()
        # x and y share one factor, so directions are kept.
        self.length_scale = span[1:].max().item() / 2
        self.sides = span[1:] / self.length_scale
        self.speed_scale = self.length_scale / self.time_scale

    def to_model(self, points):
        """Return the `TXY (N, 3)` of `points` in model units."""
        T = (points.T - self.time_zero) / self.time_scale
        XY = (points.XY - self.center) / self.length_scale
        return torch.cat((T[:, None], XY), dim=-1)

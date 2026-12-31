"""Conversion from the units of the points to the model units of the networks."""

import torch
from torch import nn


class Scaling(nn.Module):
    """Convert points to model units, with the scale fixed by one set of points.

    Time maps to [0, 1] and the longer side to [-1, 1], with the middle of the region at
    the origin. `time_scale`, `length_scale` and `speed_scale` are one model unit in the
    units of the points. The scales are buffers, so they are saved with the flow and move
    with it between devices.
    """

    def __init__(self, points):
        super().__init__()
        lower = points.TXY.amin(dim=0)
        upper = points.TXY.amax(dim=0)
        span = upper - lower
        self.register_buffer("start", lower[0])
        self.register_buffer("center", lower[1:] + span[1:] / 2)
        self.register_buffer("time_scale", span[0])
        # x and y share one scale, so directions are kept.
        self.register_buffer("length_scale", span[1:].max() / 2)

    @property
    def speed_scale(self):
        """One model unit of speed, in the units of the points."""
        return self.length_scale / self.time_scale

    def forward(self, TXY):
        """Return `TXY (N, 3)` in the units of the points as `(N, 3)` in model units."""
        T = (TXY[:, :1] - self.start) / self.time_scale
        XY = (TXY[:, 1:] - self.center) / self.length_scale
        return torch.cat((T, XY), dim=-1)

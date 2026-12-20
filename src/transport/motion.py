"""A flow and the velocity that it implies.

A flow changes Eulerian coordinates (time, position) into Lagrangian ones: the time and
the position at time zero of the parcel found there. Tensors are in model units here.
Only `sample` takes and returns the units of the points.
"""

import torch
from torch import nn

from .samples import VelocitySample


class Flow(nn.Module):
    """The Lagrangian coordinates of every time and position.

    Time zero is the first time of the scaling. Subclasses define `evaluate`, which must
    leave the time as it is, be invertible in position and be the identity at time zero.
    """

    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling

    @property
    def velocity(self):
        """The velocity of this flow, sharing its parameters."""
        return Velocity(self)

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        raise NotImplementedError


class Velocity(nn.Module):
    """The velocity of a flow, by differentiating it."""

    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.scaling = flow.scaling

    def evaluate(self, TXY):
        """Return the velocity `UV (N, 2)` at `TXY (N, 3)`.

        A parcel keeps its Lagrangian position (a, b), so a_t + u a_x + v a_y = 0 and
        b_t + u b_x + v b_y = 0. The velocity (u, v) solves these two equations.
        """
        # The derivatives keep their own graph only when the parameters are being trained.
        training = torch.is_grad_enabled()
        with torch.enable_grad():
            TXY = TXY.detach().requires_grad_(True)
            lagrangian = self.flow.evaluate(TXY)
            # Rows do not affect one another, so the gradient of a sum over rows holds
            # the gradient of every row, in the order (t, x, y).
            grad_a = torch.autograd.grad(
                lagrangian[:, 1].sum(),
                TXY,
                retain_graph=True,
                create_graph=training,
            )[0]
            grad_b = torch.autograd.grad(
                lagrangian[:, 2].sum(),
                TXY,
                create_graph=training,
            )[0]
        a_t = grad_a[:, 0]
        a_x = grad_a[:, 1]
        a_y = grad_a[:, 2]
        b_t = grad_b[:, 0]
        b_x = grad_b[:, 1]
        b_y = grad_b[:, 2]
        # Cramer's rule for the two equations.
        determinant = a_x * b_y - a_y * b_x
        u = (a_y * b_t - b_y * a_t) / determinant
        v = (b_x * a_t - a_x * b_t) / determinant
        return torch.stack((u, v), dim=-1)

    def sample(self, points, device="cpu"):
        """Return the velocity at `points` as a sample in their units, computed on `device`."""
        # The fit calls this while the parameters are on its device, so the parameters
        # go back to wherever they are now.
        home = "cpu"
        for parameter in self.parameters():
            home = parameter.device
        TXY = self.scaling.to_model(points).to(device)
        self.to(device)
        try:
            with torch.no_grad():
                UV = self.evaluate(TXY)
        finally:
            self.to(home)
        UV = self.scaling.speed_scale * UV.cpu()
        return VelocitySample(points, UV, points.velocity_units)

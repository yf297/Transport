"""A continuous velocity and its flow, each of which gives the other.

A flow changes Eulerian coordinates (time, position) into Lagrangian ones: the time and
the position at time zero of the parcel found there. Tensors are in model units here.
Only `sample` takes and returns the units of the points.
"""

import torch
from torch import nn
from torchdiffeq import odeint

from .samples import VelocitySample

# The ODE solver and its error tolerances in model units.
_SOLVER = "dopri5"
_RTOL = 1e-5
_ATOL = 1e-6


def _sample(motion, points, device):
    """Return `motion` at `points` in model units, computed on `device`."""
    TXY = motion.scaling.to_model(points).to(device)
    home = "cpu"
    for parameter in motion.parameters():
        home = parameter.device
    motion.to(device)
    try:
        with torch.no_grad():
            values = motion.evaluate(TXY)
    finally:
        # The parameters go back to where they were, even when the computation fails.
        motion.to(home)
    return values.cpu()


class Velocity(nn.Module):
    """A velocity at every time and position. Subclasses define `evaluate`."""

    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling

    @property
    def flow(self):
        """The flow of this velocity, sharing its parameters."""
        return IntegratedFlow(self)

    def evaluate(self, TXY):
        """Return the velocity `UV (N, 2)` at `TXY (N, 3)`."""
        raise NotImplementedError

    def sample(self, points, device="cpu"):
        """Return the velocity at `points` as a sample in their units."""
        UV = self.scaling.speed_scale * _sample(self, points, device)
        return VelocitySample(points, UV, points.velocity_units)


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
        return DerivedVelocity(self)

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        raise NotImplementedError

    def sample(self, points, device="cpu"):
        """Return `points` in Lagrangian coordinates, in their units."""
        lagrangian = _sample(self, points, device)
        XY = self.scaling.positions(lagrangian[:, 1:])
        # The times are copied, since converting them back could round them.
        TXY = torch.cat((points.T[:, None], XY), dim=-1)
        return points.replace(TXY, grid=None)


class IntegratedFlow(Flow):
    """The flow of a velocity, by solving the ODE back to time zero."""

    def __init__(self, source):
        super().__init__(source.scaling)
        self.source = source

    @property
    def velocity(self):
        """The velocity that this flow integrates."""
        return self.source

    def _rate(self, s, TXY):
        """Return the rate of change in `s`, which runs from 0 at time T to 1 at time zero."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        UV = self.source.evaluate(torch.cat((T - T * s, XY), dim=-1))
        return torch.cat((torch.zeros_like(T), -T * UV), dim=-1)

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        s = torch.tensor([0.0, 1.0], dtype=TXY.dtype, device=TXY.device)
        solution = odeint(self._rate, TXY, s, method=_SOLVER, rtol=_RTOL, atol=_ATOL)
        # The solver carries the time along unchanged, so its last state is the answer.
        return solution[-1]


class DerivedVelocity(Velocity):
    """The velocity of a flow, by differentiating it."""

    def __init__(self, source):
        super().__init__(source.scaling)
        self.source = source

    @property
    def flow(self):
        """The flow that this velocity differentiates."""
        return self.source

    def evaluate(self, TXY):
        """Return the velocity `UV (N, 2)`, which is -(d flow / dx)^-1 d flow / dt."""
        # The derivatives keep their own graph only when the parameters are being trained.
        training = torch.is_grad_enabled()
        with torch.enable_grad():
            TXY = TXY.detach().requires_grad_(True)
            lagrangian = self.source.evaluate(TXY)
            # Columns 1 and 2 are the position at time zero. Each row of its Jacobian
            # holds d/dt, d/dx and d/dy.
            row_x = torch.autograd.grad(
                lagrangian[:, 1].sum(),
                TXY,
                retain_graph=True,
                create_graph=training,
            )[0]
            row_y = torch.autograd.grad(
                lagrangian[:, 2].sum(),
                TXY,
                create_graph=training,
            )[0]
        determinant = row_x[:, 1] * row_y[:, 2] - row_x[:, 2] * row_y[:, 1]
        u = (row_x[:, 2] * row_y[:, 0] - row_y[:, 2] * row_x[:, 0]) / determinant
        v = (row_y[:, 1] * row_x[:, 0] - row_x[:, 1] * row_y[:, 0]) / determinant
        return torch.stack((u, v), dim=-1)

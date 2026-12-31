"""Neural networks of the transport model: the flow, the warp of its labels, and the scale."""

import math

import torch
from torch import nn

from ..samples import VelocitySample

# ----------------------------------------------------------------------------- networks

# The log of a coupling's scale stays within this, so no coupling stretches or squeezes
# a coordinate by more than its exponential.
_MAX_LOG_SCALE = 0.5
# A twist starts with its center drawn uniformly within this of the origin, in model
# units, and with this width.
_TWIST_CENTER_RANGE = 0.75
_TWIST_WIDTH = 0.5


def _hidden_layers(inputs, hidden, depth):
    """Return the layers of a tanh network with `depth` hidden layers of width `hidden`.

    The layers take `inputs` values to `hidden` features. The last layer, which each
    network adds and starts in its own way, is not among them.
    """
    layers = []
    width = inputs
    for layer in range(depth):
        layers.append(nn.Linear(width, hidden))
        layers.append(nn.Tanh())
        width = hidden
    return layers


# ----------------------------------------------------------------------------- flow

# The velocity is computed this many points at a time, which bounds the memory it takes.
_CHUNK = 100000


class NeuralFlow(nn.Module):
    """A flow of `n_blocks` blocks, each invertible in position and the identity at time zero.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves. It passes x
    through one `FlowBlock` after another, whose networks have `depth` hidden layers of
    width `hidden`. `depth` is at least 1.

    `forward` works in model units, and `velocity` in the units of the points.
    """

    def __init__(self, scaling, hidden=48, depth=4, n_blocks=5):
        super().__init__()
        self.scaling = scaling
        blocks = []
        for index in range(n_blocks):
            blocks.append(FlowBlock(hidden, depth))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, TXY):
        """Return the labels `(N, 2)` of `TXY (N, 3)`."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        for block in self.blocks:
            XY = block(T, XY)
        return XY

    def velocity(self, points):
        """Return the velocity at `points` as a sample in their units, by differentiating the flow.

        A parcel keeps its label (a, b), so a_t + u a_x + v a_y = 0 and
        b_t + u b_x + v b_y = 0. The velocity (u, v) solves these two equations.
        """
        # The velocity is computed where the parameters are, `_CHUNK` points at a time.
        device = next(self.parameters()).device
        TXY = self.scaling(points.TXY.to(device))
        parts = []
        for start in range(0, len(TXY), _CHUNK):
            UV = self.scaling.speed_scale * self._velocity(TXY[start : start + _CHUNK])
            parts.append(UV.cpu())
        return VelocitySample(points, torch.cat(parts, dim=0), points.velocity_units)

    def _velocity(self, TXY):
        """Return the velocity `(N, 2)` in model units at `TXY (N, 3)` in model units."""
        TXY.requires_grad_(True)
        label = self(TXY)
        # Rows do not affect one another, so the gradient of a sum over rows holds the
        # gradient of every row, in the order (t, x, y).
        grad_a = torch.autograd.grad(label[:, 0].sum(), TXY, retain_graph=True)[0]
        grad_b = torch.autograd.grad(label[:, 1].sum(), TXY)[0]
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


class FlowBlock(nn.Module):
    """An invertible block: a coupling that moves x, a coupling that moves y, then a twist.

    Each part is the identity at time zero, so the block is too.
    """

    def __init__(self, hidden, depth):
        super().__init__()
        self.coupling_x = FlowCoupling(hidden, depth, moved=0)
        self.coupling_y = FlowCoupling(hidden, depth, moved=1)
        self.twist = FlowTwist(hidden, depth)

    def forward(self, T, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)` at times `T (N, 1)`."""
        XY = self.coupling_x(T, XY)
        XY = self.coupling_y(T, XY)
        XY = self.twist(T, XY)
        return XY


class FlowCoupling(nn.Module):
    """A coupling that scales and shifts one coordinate by a tanh network of the other and time.

    `moved` is the coordinate that changes, 0 for x and 1 for y. The network gives the
    rates of the log of the scale and of the shift, which time multiplies, so both are
    zero at time zero. The log of the scale is kept within `_MAX_LOG_SCALE` by a tanh. The
    network starts near zero. The bias of its last layer moves every position at the same
    rate, as a uniform wind does.

    The coupling is invertible because the scale is positive and the other coordinate does
    not change.
    """

    def __init__(self, hidden, depth, moved):
        super().__init__()
        self.moved = moved
        self.fixed = 1 - moved
        layers = _hidden_layers(2, hidden, depth)
        last = nn.Linear(hidden, 2)
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.network = nn.Sequential(*layers)

    def forward(self, T, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)` at times `T (N, 1)`."""
        fixed = XY[:, self.fixed]
        inputs = torch.cat((fixed[:, None], T), dim=-1)
        rates = self.network(inputs)
        log_scale = _MAX_LOG_SCALE * torch.tanh(T[:, 0] * rates[:, 0])
        shift = T[:, 0] * rates[:, 1]
        moved = XY[:, self.moved] * torch.exp(log_scale) + shift
        if self.moved == 0:
            return torch.stack((moved, fixed), dim=-1)
        return torch.stack((fixed, moved), dim=-1)


class FlowTwist(nn.Module):
    """A rotation about a center, by an angle that fades with the distance and grows with time.

    The angle is time, times a Gaussian of the distance with width `exp(log_width)`, times
    a tanh network of the squared distance in widths and of time. The center and the width
    are trained. The network starts near zero, so the twist starts near the identity, and
    the twist is the identity at time zero. It is invertible and area preserving.
    """

    def __init__(self, hidden, depth):
        super().__init__()
        self.center = nn.Parameter(torch.empty(2))
        nn.init.uniform_(self.center, -_TWIST_CENTER_RANGE, _TWIST_CENTER_RANGE)
        self.log_width = nn.Parameter(torch.tensor(math.log(_TWIST_WIDTH)))
        layers = _hidden_layers(2, hidden, depth)
        last = nn.Linear(hidden, 1)
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.network = nn.Sequential(*layers)

    def forward(self, T, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)` at times `T (N, 1)`."""
        offset = XY - self.center
        width = torch.exp(self.log_width)
        squared_distance = offset.square().sum(dim=-1) / width.square()
        inputs = torch.cat((squared_distance[:, None], T), dim=-1)
        rate = self.network(inputs)[:, 0]
        theta = T[:, 0] * torch.exp(-0.5 * squared_distance) * rate
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        x = offset[:, 0]
        y = offset[:, 1]
        rotated = torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)
        return self.center + rotated


# ----------------------------------------------------------------------------- warp


class NeuralWarp(nn.Module):
    """A warp of `n_blocks` blocks that deforms the labels of the flow, the same at every time.

    Each block is two affine couplings, one for each coordinate, and a twist. The networks
    of the couplings have `depth` hidden layers of width `hidden`. The warp starts near the
    identity, and does not change the velocity of the flow.
    """

    def __init__(self, hidden=4, depth=1, n_blocks=2):
        super().__init__()
        blocks = []
        for index in range(n_blocks):
            blocks.append(WarpBlock(hidden, depth))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, XY):
        """Return the warped labels `(N, 2)` of labels `XY (N, 2)`."""
        for block in self.blocks:
            XY = block(XY)
        return XY


class WarpBlock(nn.Module):
    """An invertible block: a coupling that moves x, a coupling that moves y, then a twist."""

    def __init__(self, hidden, depth):
        super().__init__()
        self.coupling_x = AffineCoupling(hidden, depth, moved=0)
        self.coupling_y = AffineCoupling(hidden, depth, moved=1)
        self.twist = Twist()

    def forward(self, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)`."""
        XY = self.coupling_x(XY)
        XY = self.coupling_y(XY)
        XY = self.twist(XY)
        return XY


class AffineCoupling(nn.Module):
    """A coupling that scales and shifts one coordinate by a tanh network of the other.

    `moved` is the coordinate that changes, 0 for x and 1 for y. The network gives the log
    of the scale, kept within `_MAX_LOG_SCALE` by a tanh, and the shift. It starts near
    zero, so the coupling starts near the identity. The coupling is invertible because the
    scale is positive and the other coordinate does not change.
    """

    def __init__(self, hidden, depth, moved):
        super().__init__()
        self.moved = moved
        self.fixed = 1 - moved
        layers = _hidden_layers(1, hidden, depth)
        last = nn.Linear(hidden, 2, bias=False)
        nn.init.normal_(last.weight, std=1e-3)
        layers.append(last)
        self.network = nn.Sequential(*layers)

    def forward(self, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)`."""
        fixed = XY[:, self.fixed]
        output = self.network(fixed[:, None])
        log_scale = _MAX_LOG_SCALE * torch.tanh(output[:, 0])
        shift = output[:, 1]
        moved = XY[:, self.moved] * torch.exp(log_scale) + shift
        if self.moved == 0:
            return torch.stack((moved, fixed), dim=-1)
        return torch.stack((fixed, moved), dim=-1)


class Twist(nn.Module):
    """A rotation about a center, by an angle that fades with the distance from it.

    The angle is `angle` at the center, times a Gaussian of the distance with width
    `exp(log_width)`. The center, the width and the angle are trained. The twist starts
    near the identity, and is invertible and area preserving.
    """

    def __init__(self):
        super().__init__()
        self.center = nn.Parameter(torch.empty(2))
        nn.init.uniform_(self.center, -_TWIST_CENTER_RANGE, _TWIST_CENTER_RANGE)
        self.log_width = nn.Parameter(torch.tensor(math.log(_TWIST_WIDTH)))
        self.angle = nn.Parameter(torch.empty(()))
        nn.init.normal_(self.angle, std=1e-3)

    def forward(self, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)`."""
        offset = XY - self.center
        squared_distance = offset.square().sum(dim=-1)
        width = torch.exp(self.log_width)
        theta = self.angle * torch.exp(-0.5 * squared_distance / width.square())
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        x = offset[:, 0]
        y = offset[:, 1]
        rotated = torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)
        return self.center + rotated


# ----------------------------------------------------------------------------- scale


class NeuralScale(nn.Module):
    """The log of a scale of the scalar that varies with the label: a tanh network.

    The network has `depth` hidden layers of width `hidden`. `depth` is at least 1. It
    starts at zero, so the scale is 1 everywhere, and the bias of its last layer is the
    log of the overall scale.
    """

    def __init__(self, hidden=16, depth=1):
        super().__init__()
        self.network = nn.Sequential(*_hidden_layers(2, hidden, depth))
        self.last = nn.Linear(hidden, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, XY):
        """Return the log of the scale `(N,)` at labels `XY (N, 2)`."""
        features = self.network(XY)
        log_scale = self.last(features)
        return log_scale[:, 0]

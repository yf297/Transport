"""Neural networks of the transport model: the flow, the warp of its labels, and the scale."""

import math

import torch
from torch import nn

from ..samples import VelocitySample

# The Lipschitz constant of a block's network is kept at or below this. It is under 1, so
# every block is invertible.
_LIPSCHITZ_LIMIT = 0.95
# The velocity is computed this many points at a time, which bounds the memory it takes.
_CHUNK = 100000
# The power iterations that find the largest singular value of a weight when a block is
# made, and that refine it each time the block is used.
_START_ITERATIONS = 200
_ITERATIONS = 1
# The log of a coupling's scale stays within this, so no coupling stretches or squeezes
# a coordinate by more than its exponential.
_MAX_LOG_SCALE = 0.5
# A twist starts with its center drawn uniformly within this of the origin, in model
# units, and with this width.
_TWIST_CENTER_RANGE = 0.75
_TWIST_WIDTH = 0.5


def _shrink_factor(block):
    """Return the factor that keeps the Lipschitz constant of a block's network at the limit.

    The constant is at most the product of the largest singular values of the weights of
    the block's linear layers, because tanh is never steeper than 1. The factor is 1 when
    that product is below `_LIPSCHITZ_LIMIT`.
    """
    bound = 1.0
    for layer in block.modules():
        if isinstance(layer, nn.Linear):
            bound = bound * _spectral_norm(layer)
    return _LIPSCHITZ_LIMIT / bound.clamp(min=_LIPSCHITZ_LIMIT)


def _spectral_norm(layer):
    """Return the largest singular value of a linear layer's weight, by power iteration.

    The layer keeps `direction`, the left singular vector of that value, which
    `_ITERATIONS` iterations refine on every call, so the value follows the weight as it
    trains. The value is differentiable in the weight, with the singular vectors held fixed.
    """
    weight = layer.weight
    with torch.no_grad():
        u = layer.direction
        for iteration in range(_ITERATIONS):
            v = nn.functional.normalize(weight.T @ u, dim=0)
            u = nn.functional.normalize(weight @ v, dim=0)
        layer.direction.copy_(u)
    return u @ weight @ v


def _start_directions(block):
    """Give every linear layer of a new block the `direction` that `_spectral_norm` keeps.

    It starts as the same vector for every layer and is refined by `_START_ITERATIONS`
    iterations, so that the first estimates are already close.
    """
    for layer in block.modules():
        if isinstance(layer, nn.Linear):
            direction = torch.ones(layer.out_features)
            layer.register_buffer("direction", nn.functional.normalize(direction, dim=0))
            with torch.no_grad():
                for iteration in range(_START_ITERATIONS):
                    _spectral_norm(layer)


class NeuralFlow(nn.Module):
    """A flow of `n_blocks` residual blocks, each invertible in position.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves. It passes x through
    one `ResidualBlock` after another, each with `depth` hidden layers of width `hidden`.
    `depth` is at least 1.

    `forward` works in model units, and `velocity` in the units of the points.
    """

    def __init__(self, scaling, hidden=48, depth=4, n_blocks=5):
        super().__init__()
        self.scaling = scaling
        blocks = []
        for index in range(n_blocks):
            blocks.append(ResidualBlock(hidden, depth))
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


class ResidualBlock(nn.Module):
    """A block that moves x to x + t g(t, x), which leaves x in place at time zero.

    g is a tanh network that starts near zero, plus the bias of its last layer, which moves
    every position at the same rate, as a uniform wind does. The first layer of the network
    is W x + b + t c. The time enters only through c, `time_bias`, so every weight matrix
    acts on position alone. The block is invertible in x for times from 0 to 1, because the
    network is shrunk until its Lipschitz constant in x is at most `_LIPSCHITZ_LIMIT`.
    """

    def __init__(self, hidden, depth):
        super().__init__()
        self.first = nn.Linear(2, hidden)
        # The features start steady in time.
        self.time_bias = nn.Parameter(torch.zeros(hidden))
        layers = []
        for layer in range(depth - 1):
            layers.append(nn.Tanh())
            layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.Tanh())
        self.middle = nn.Sequential(*layers)
        self.last = nn.Linear(hidden, 2)
        nn.init.normal_(self.last.weight, std=1e-3)
        # The bias of the last layer is a uniform wind. It starts at none.
        nn.init.zeros_(self.last.bias)
        _start_directions(self)

    def forward(self, T, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)` at times `T (N, 1)`."""
        shrink = _shrink_factor(self)
        features = self.first(XY) + T * self.time_bias
        features = self.middle(features)
        # The bias is added after the shrinking, so the limit does not scale it.
        g = shrink * nn.functional.linear(features, self.last.weight) + self.last.bias
        return XY + T * g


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
        layers = []
        width = 1
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        last = nn.Linear(width, 2, bias=False)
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


class NeuralScale(nn.Module):
    """The log of a scale of the scalar that varies with the label: a tanh network.

    The network has `depth` hidden layers of width `hidden`. `depth` is at least 1. It
    starts at zero, so the scale is 1 everywhere, and the bias of its last layer is the
    log of the overall scale.
    """

    def __init__(self, hidden=16, depth=1):
        super().__init__()
        layers = []
        width = 2
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        self.network = nn.Sequential(*layers)
        self.last = nn.Linear(hidden, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, XY):
        """Return the log of the scale `(N,)` at labels `XY (N, 2)`."""
        features = self.network(XY)
        log_scale = self.last(features)
        return log_scale[:, 0]

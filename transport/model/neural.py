"""Neural networks of the transport model: the flow, and the warp of its labels."""

import torch
from torch import nn

from ..samples import VelocitySample

# The Lipschitz constant of a block's network is kept at or below this. It is under 1, so
# every block is invertible.
_LIPSCHITZ_LIMIT = 0.95


class NeuralFlow(nn.Module):
    """A flow of `n_blocks` residual blocks, each invertible in position.

    The flow takes (t, x) to a, a label that a parcel keeps as it moves. It passes x through
    one `ResidualBlock` after another, each with `depth` hidden layers of width `hidden`.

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
        # The velocity is computed where the parameters are.
        device = self.blocks[0].time_bias.device
        TXY = self.scaling.to_model(points).to(device)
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
        UV = torch.stack((u, v), dim=-1)
        UV = self.scaling.speed_scale * UV.cpu()
        return VelocitySample(points, UV, points.velocity_units)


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

    def forward(self, T, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)` at times `T (N, 1)`."""
        bound = self.lipschitz_bound()
        shrink = _LIPSCHITZ_LIMIT / bound.clamp(min=_LIPSCHITZ_LIMIT)
        features = self.first(XY) + T * self.time_bias
        features = self.middle(features)
        # The bias is added after the shrinking, so the limit does not scale it.
        g = shrink * nn.functional.linear(features, self.last.weight) + self.last.bias
        return XY + T * g

    def lipschitz_bound(self):
        """Return a bound on the Lipschitz constant in position of the network.

        It is the product of the largest singular values of the weights, since tanh is
        never steeper than 1. The time is in none of the weights.
        """
        bound = torch.linalg.matrix_norm(self.first.weight, ord=2)
        for module in self.middle:
            if isinstance(module, nn.Linear):
                bound = bound * torch.linalg.matrix_norm(module.weight, ord=2)
        bound = bound * torch.linalg.matrix_norm(self.last.weight, ord=2)
        return bound


class NeuralWarp(nn.Module):
    """A warp of `n_blocks` blocks that deforms the labels of the flow, the same at every time.

    It passes a label through one `WarpBlock` after another, each with `depth` hidden layers
    of width `hidden`. It starts near the identity, and does not change the velocity of
    the flow.
    """

    def __init__(self, hidden=16, depth=2, n_blocks=2):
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
    """A block that moves x to x + g(x), where g is a tanh network that starts near zero.

    The block is invertible because g is shrunk until its Lipschitz constant is at most
    `_LIPSCHITZ_LIMIT`.
    """

    def __init__(self, hidden, depth):
        super().__init__()
        layers = []
        width = 2
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        last = nn.Linear(hidden, 2, bias=False)
        nn.init.normal_(last.weight, std=1e-3)
        layers.append(last)
        self.network = nn.Sequential(*layers)

    def forward(self, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)`."""
        bound = self.lipschitz_bound()
        shrink = _LIPSCHITZ_LIMIT / bound.clamp(min=_LIPSCHITZ_LIMIT)
        return XY + shrink * self.network(XY)

    def lipschitz_bound(self):
        """Return a bound on the Lipschitz constant of the network.

        It is the product of the largest singular values of the weights, since tanh is
        never steeper than 1.
        """
        bound = torch.linalg.matrix_norm(self.network[0].weight, ord=2)
        for module in self.network[1:]:
            if isinstance(module, nn.Linear):
                bound = bound * torch.linalg.matrix_norm(module.weight, ord=2)
        return bound

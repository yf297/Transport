"""The flow and the warp, neural networks that are invertible in position."""

import torch
from torch import nn

from ..samples import VelocitySample

# The largest Lipschitz constant in position that a block's network may have. It must be
# below 1 for the block to be invertible.
_LIPSCHITZ_LIMIT = 0.95


class NeuralFlow(nn.Module):
    """A flow of `n_blocks` residual blocks, each invertible in position.

    The flow takes (t, x) to a, the position at time zero. A block moves x to
    x + T f(T, x), where f is a tanh network with `depth` hidden layers of width `hidden`.
    It is the identity at time zero. It is invertible because T is at most 1 and the last
    layer of f is shrunk until the Lipschitz constant of f in x is at most
    `_LIPSCHITZ_LIMIT`.

    `forward` works in model units, and `velocity` in the units of the points.
    """

    def __init__(self, scaling, hidden=48, depth=4, n_blocks=5):
        super().__init__()
        self.scaling = scaling
        self.blocks = _residual_blocks(3, hidden, depth, n_blocks)
        with torch.no_grad():
            for network in self.blocks:
                # The features start nearly steady in time.
                network[0].weight[:, 0] *= 0.1

    def forward(self, TXY):
        """Return the positions at time zero `(N, 2)` of `TXY (N, 3)`."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        for network in self.blocks:
            bound = _lipschitz_bound(network, 1)
            shrink = _LIPSCHITZ_LIMIT / bound.clamp(min=_LIPSCHITZ_LIMIT)
            block_TXY = torch.cat((T, XY), dim=-1)
            features = network[:-1](block_TXY)
            last = network[-1]
            # Only the weight shrinks, since the bias does not change the constant.
            step = shrink * nn.functional.linear(features, last.weight) + last.bias
            XY = XY + T * step
        return XY

    def velocity(self, points):
        """Return the velocity at `points` as a sample in their units, by differentiating the flow.

        A parcel keeps its position at time zero (a, b), so a_t + u a_x + v a_y = 0 and
        b_t + u b_x + v b_y = 0. The velocity (u, v) solves these two equations.
        """
        # The velocity is computed where the parameters are.
        device = self.blocks[0][0].weight.device
        TXY = self.scaling.to_model(points).to(device)
        TXY.requires_grad_(True)
        position = self(TXY)
        # Rows do not affect one another, so the gradient of a sum over rows holds the
        # gradient of every row, in the order (t, x, y).
        grad_a = torch.autograd.grad(position[:, 0].sum(), TXY, retain_graph=True)[0]
        grad_b = torch.autograd.grad(position[:, 1].sum(), TXY)[0]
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


class NeuralWarp(nn.Module):
    """A warp of `n_blocks` residual blocks, each invertible.

    The warp takes a position to a position, and does not depend on time. A block moves x
    to x + g(x), where g is a tanh network with `depth` hidden layers of width `hidden`. It
    is invertible because the last layer of g is shrunk until the Lipschitz constant of g
    is at most `_LIPSCHITZ_LIMIT`. The warp starts close to the identity. Positions are in
    model units.
    """

    def __init__(self, hidden=16, depth=2, n_blocks=2):
        super().__init__()
        self.blocks = _residual_blocks(2, hidden, depth, n_blocks)

    def forward(self, XY):
        """Return the warped positions `(N, 2)` of `XY (N, 2)`."""
        for network in self.blocks:
            bound = _lipschitz_bound(network, 0)
            shrink = _LIPSCHITZ_LIMIT / bound.clamp(min=_LIPSCHITZ_LIMIT)
            features = network[:-1](XY)
            last = network[-1]
            # Only the weight shrinks, since the bias does not change the constant.
            step = shrink * nn.functional.linear(features, last.weight) + last.bias
            XY = XY + step
        return XY


def _residual_blocks(n_inputs, hidden, depth, n_blocks):
    """Return `n_blocks` networks from `n_inputs` numbers to a step in (x, y), each near zero."""
    networks = []
    for block in range(n_blocks):
        layers = []
        width = n_inputs
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        last = nn.Linear(width, 2)
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        layers.append(last)
        networks.append(nn.Sequential(*layers))
    return nn.ModuleList(networks)


def _lipschitz_bound(network, n_times):
    """Return a bound on the Lipschitz constant in position of one block's network.

    It is the product of the largest singular values of the weights, since tanh is never
    steeper than 1. The first `n_times` inputs of the network are times: 1 for the flow
    and 0 for the warp.
    """
    # The columns of the first layer that take a time do not act on position.
    bound = torch.linalg.matrix_norm(network[0].weight[:, n_times:], ord=2)
    for module in network[1:]:
        if isinstance(module, nn.Linear):
            bound = bound * torch.linalg.matrix_norm(module.weight, ord=2)
    return bound

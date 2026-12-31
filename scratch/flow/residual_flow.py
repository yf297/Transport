"""The blocks of the flow until 2026-12-31: residual blocks shrunk to be invertible.

`ResidualBlock` and the shrinking helpers were in `transport/model/neural.py`, where
`NeuralFlow` built one `ResidualBlock(hidden, depth)` per block and called it as
`block(T, XY)`. Replaced by `FlowBlock`: two affine couplings and a twist, with time.
"""

import torch
from torch import nn


# The Lipschitz constant of a block's network is kept at or below this. It is under 1, so
# every block is invertible.
_LIPSCHITZ_LIMIT = 0.95
# The power iterations that find the largest singular value of a weight when a block is
# made, and that refine it each time the block is used.
_START_ITERATIONS = 200
_ITERATIONS = 1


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

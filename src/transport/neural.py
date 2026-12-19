"""Neural networks for a velocity or for a flow."""

import math

import torch
from torch import nn

from .motion import Flow, Velocity

_GELU_MAX_SLOPE = 1.129
_GELU_GAIN = math.sqrt(2)
_LAST_LAYER_STD = 1e-1


class NeuralVelocity(Velocity):
    """A velocity given by a tanh network with `depth` hidden layers of width `hidden`."""

    def __init__(self, scaling, hidden=48, depth=4):
        super().__init__(scaling)
        layers = []
        width = 3
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        output = nn.Linear(width, 2)
        # The velocity starts at zero, so its flow starts as the identity.
        #nn.init.zeros_(output.weight)
        #nn.init.zeros_(output.bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    def evaluate(self, TXY):
        """Return the velocity `UV (N, 2)` at `TXY (N, 3)`."""
        return self.net(TXY)


class NeuralFlow(Flow):
    """A flow given by `n_blocks` residual blocks, each invertible in position.

    Each block's network has `depth` hidden layers of width `hidden`. The blocks stay
    invertible while `limit` times the model time is below 1.
    """

    def __init__(self, scaling, hidden=48, depth=4, n_blocks=5, limit=0.95):
        super().__init__(scaling)
        self.slope_factor = _GELU_MAX_SLOPE**depth
        blocks = []
        for block in range(n_blocks):
            blocks.append(_ResidualBlock(hidden, depth, limit))
        self.blocks = nn.ModuleList(blocks)

    def _lipschitz_bounds(self):
        """Return a bound on each block's Lipschitz constant in position, `(n_blocks,)`."""
        first = []
        middle = []
        last = []
        for block in self.blocks:
            linears = block.linears()
            # The time column does not act on position.
            first.append(linears[0].weight[:, 1:])
            for linear in linears[1:-1]:
                middle.append(linear.weight)
            last.append(linears[-1].weight)
        n_blocks = len(self.blocks)
        # One batched call per weight shape is faster than one call per layer.
        first_norms = torch.linalg.matrix_norm(torch.stack(first), ord=2)
        middle_norms = torch.linalg.matrix_norm(torch.stack(middle), ord=2)
        last_norms = torch.linalg.matrix_norm(torch.stack(last), ord=2)
        middle_products = middle_norms.reshape(n_blocks, -1).prod(dim=1)
        return self.slope_factor * first_norms * middle_products * last_norms

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        # Shrinking the last layers keeps every Lipschitz constant at most 1.
        shrinks = 1.0 / self._lipschitz_bounds().clamp(min=1.0)
        for block, shrink in zip(self.blocks, shrinks):
            XY = block(torch.cat((T, XY), dim=-1), shrink)
        return torch.cat((T, XY), dim=-1)


class _ResidualBlock(nn.Module):
    """One step x + limit * T * f(T, x), the identity at time zero."""

    def __init__(self, hidden, depth, limit):
        super().__init__()
        self.limit = limit
        self.net = _gelu_network(hidden, depth)

    def linears(self):
        """Return the network's linear layers in order."""
        layers = []
        for module in self.net:
            if isinstance(module, nn.Linear):
                layers.append(module)
        return layers

    def forward(self, TXY, shrink):
        """Return the stepped positions `XY (N, 2)`, with the last layer shrunk."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        last = self.net[-1]
        hidden = self.net[:-1](TXY)
        step = shrink * nn.functional.linear(hidden, last.weight) + last.bias
        return XY + self.limit * T * step


def _gelu_network(hidden, depth, time_scale=0.1, bias_spread=1.0):
    """Return a network from (T, x, y) to a step (x, y) that starts at zero and steady in time."""
    layers = [nn.Linear(3, hidden), nn.GELU()]
    for layer in range(depth - 1):
        layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.GELU())
    layers.append(nn.Linear(hidden, 2))

    for module in layers[:-1]:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=_GELU_GAIN)
            nn.init.zeros_(module.bias)
    with torch.no_grad():
        first = layers[0]
        first.weight[:, 0] *= time_scale                    # features start steady in time
        first.bias.uniform_(-bias_spread, bias_spread)      # units bend at different places, not all at the centre
    nn.init.normal_(layers[-1].weight, std=_LAST_LAYER_STD)
    nn.init.normal_(layers[-1].bias, std=_LAST_LAYER_STD)
    return nn.Sequential(*layers)
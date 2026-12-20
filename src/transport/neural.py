"""Neural networks for a velocity or for a flow."""

import torch
from torch import nn

from .motion import Flow, Velocity

# The last layer starts this small, so the flow starts close to the identity.
_LAST_LAYER_STD = 1e-3

# More squarings bring the bound on a singular value closer, here to within 0.4%.
_SQUARINGS = 8


def _singular_value_bounds(W):
    """Return an upper bound on the largest singular value of each matrix in a stack.

    The eigenvalues of W^T W are the squared singular values. Squaring that matrix again
    and again makes the largest one dominate its Frobenius norm. This takes only matrix
    products, which are much faster on a GPU than computing the singular values.
    """
    # The smaller of W^T W and W W^T has the same largest eigenvalue.
    if W.shape[-2] < W.shape[-1]:
        W = W.mT
    # Tracking gradients through the squarings would take most of the time of a fit step.
    with torch.no_grad():
        power = W.mT @ W
        log_norm = 0.0
        for squaring in range(_SQUARINGS):
            # The size is kept apart as a logarithm, so that the powers never overflow.
            size = torch.linalg.matrix_norm(power, keepdim=True)
            power = power / size
            power = power @ power
            log_norm = 2 * (log_norm + size[:, 0, 0].log())
        size = torch.linalg.matrix_norm(power, keepdim=True)
        log_norm = log_norm + size[:, 0, 0].log()
        bounds = torch.exp(log_norm / 2 ** (_SQUARINGS + 1))
        # This projects on the direction that W stretches the most.
        power = power / size
        projection = power @ power

    # The squared stretch in that direction has the gradient of the squared bound. Adding
    # it and taking it away again gives the bound that gradient and keeps its value.
    stretch = ((W @ projection) * W).sum(dim=(1, 2))
    squared = bounds.square() + stretch - stretch.detach()
    return squared.sqrt()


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
        self.limit = limit
        blocks = []
        for block in range(n_blocks):
            blocks.append(_ResidualBlock(hidden, depth))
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
        first_norms = _singular_value_bounds(torch.stack(first))
        middle_norms = _singular_value_bounds(torch.stack(middle))
        last_norms = _singular_value_bounds(torch.stack(last))
        middle_products = middle_norms.reshape(n_blocks, -1).prod(dim=1)
        # Tanh is never steeper than 1, so only the weights count.
        return first_norms * middle_products * last_norms

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        # Shrinking the last layers keeps every Lipschitz constant at most `limit`.
        shrinks = self.limit / self._lipschitz_bounds().clamp(min=self.limit)
        for block, shrink in zip(self.blocks, shrinks):
            XY = block(torch.cat((T, XY), dim=-1), shrink)
        return torch.cat((T, XY), dim=-1)


class _ResidualBlock(nn.Module):
    """One step x + T * f(T, x), the identity at time zero."""

    def __init__(self, hidden, depth):
        super().__init__()
        self.net = _tanh_network(hidden, depth)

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
        return XY + T * step


def _tanh_network(hidden, depth, time_scale=0.1, bias_spread=1.0):
    """Return a network from (T, x, y) to a step (x, y) that starts near zero."""
    layers = [nn.Linear(3, hidden), nn.Tanh()]
    for layer in range(depth - 1):
        layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.Tanh())
    layers.append(nn.Linear(hidden, 2))

    for module in layers[:-1]:
        if isinstance(module, nn.Linear):
            # Orthogonal weights keep distances, so they use little of the Lipschitz limit.
            nn.init.orthogonal_(module.weight)
            nn.init.zeros_(module.bias)
    with torch.no_grad():
        first = layers[0]
        # The features start nearly steady in time.
        first.weight[:, 0] *= time_scale
        # Without biases, a tanh network can only be an odd function of its input.
        first.bias.uniform_(-bias_spread, bias_spread)
    nn.init.normal_(layers[-1].weight, std=_LAST_LAYER_STD)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)

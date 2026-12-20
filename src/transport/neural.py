"""Neural networks for a flow and for a warp of the positions at time zero."""

import torch
from torch import nn

from .motion import Flow


class NeuralFlow(Flow):
    """A flow made of `n_blocks` residual blocks, each invertible in position.

    Each block moves the positions x to x + T f(T, x), where f is its own tanh network
    with `depth` hidden layers of width `hidden`. A block is the identity at time zero,
    and it is invertible while T times the Lipschitz constant of f in x stays below 1.
    Model time is at most 1 on the data, so the last layer of every f is shrunk until
    that constant is at most `limit`.
    """

    def __init__(self, scaling, hidden=48, depth=4, n_blocks=5, limit=0.95):
        super().__init__(scaling)
        self.limit = limit
        self.blocks = _residual_blocks(3, hidden, depth, n_blocks)
        with torch.no_grad():
            for network in self.blocks:
                # The features start nearly steady in time.
                network[0].weight[:, 0] *= 0.1

    def evaluate(self, TXY):
        """Return the Lagrangian coordinates `(N, 3)` of `TXY (N, 3)`."""
        T = TXY[:, :1]
        XY = TXY[:, 1:]
        # Column 0 of each first layer takes the time, which does not act on position.
        bounds = _lipschitz_bounds(self.blocks, first_column=1)
        shrinks = self.limit / bounds.clamp(min=self.limit)
        for network, shrink in zip(self.blocks, shrinks):
            block_TXY = torch.cat((T, XY), dim=-1)
            features = network[:-1](block_TXY)
            last = network[-1]
            # The bias does not change the Lipschitz constant, so only the weight shrinks.
            step = shrink * nn.functional.linear(features, last.weight) + last.bias
            # Taking T and x from the block's input, rather than from outside the loop,
            # keeps the order in which autograd adds up gradients, so fits reproduce exactly.
            XY = block_TXY[:, 1:] + block_TXY[:, :1] * step
        return torch.cat((T, XY), dim=-1)


class NeuralWarp(nn.Module):
    """A warp of the positions at time zero, made of `n_blocks` invertible residual blocks.

    It is built like `NeuralFlow` without time: each block moves the positions x to
    x + f(x), where f is its own tanh network with `depth` hidden layers of width
    `hidden`. A block is invertible while the Lipschitz constant of f stays below 1, so
    the last layer of every f is shrunk until that constant is at most `limit`. The warp
    starts close to the identity. Positions are in model units.
    """

    def __init__(self, hidden=48, depth=4, n_blocks=5, limit=0.95):
        super().__init__()
        self.limit = limit
        self.blocks = _residual_blocks(2, hidden, depth, n_blocks)

    def evaluate(self, XY):
        """Return the warped positions `(N, 2)` of the positions `XY (N, 2)`."""
        bounds = _lipschitz_bounds(self.blocks, first_column=0)
        shrinks = self.limit / bounds.clamp(min=self.limit)
        for network, shrink in zip(self.blocks, shrinks):
            features = network[:-1](XY)
            last = network[-1]
            # The bias does not change the Lipschitz constant, so only the weight shrinks.
            step = shrink * nn.functional.linear(features, last.weight) + last.bias
            XY = XY + step
        return XY


def _residual_blocks(n_inputs, hidden, depth, n_blocks):
    """Return the networks of `n_blocks` residual blocks, each starting near a zero step.

    Each network goes from `n_inputs` inputs to a step in (x, y), through `depth` tanh
    layers of width `hidden`.
    """
    networks = []
    for block in range(n_blocks):
        layers = []
        width = n_inputs
        for layer in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.Tanh())
            width = hidden
        layers.append(nn.Linear(width, 2))
        network = nn.Sequential(*layers)
        first = network[0]
        last = network[-1]
        for module in network[:-1]:
            if isinstance(module, nn.Linear):
                # Orthogonal weights keep distances, so they use little of the limit.
                nn.init.orthogonal_(module.weight)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            # Without biases, a tanh network can only be an odd function of its input.
            first.bias.uniform_(-1.0, 1.0)
        # A small last layer starts every block close to the identity.
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        networks.append(network)
    return nn.ModuleList(networks)


def _lipschitz_bounds(blocks, first_column):
    """Return a bound on each block's Lipschitz constant in position, `(n_blocks,)`.

    Only the columns of each first layer from `first_column` on take positions.
    """
    first = []
    middle = []
    last = []
    for network in blocks:
        first.append(network[0].weight[:, first_column:])
        for module in network[1:-1]:
            if isinstance(module, nn.Linear):
                middle.append(module.weight)
        last.append(network[-1].weight)
    # One batched call per weight shape is faster than one call per layer.
    first_norms = _singular_value_bounds(torch.stack(first))
    middle_norms = _singular_value_bounds(torch.stack(middle))
    last_norms = _singular_value_bounds(torch.stack(last))
    middle_products = middle_norms.reshape(len(blocks), -1).prod(dim=1)
    # Tanh is never steeper than 1, so only the weights count.
    return first_norms * middle_products * last_norms


def _singular_value_bounds(W):
    """Return an upper bound on the largest singular value of each matrix in a stack.

    The eigenvalues of W^T W are the squared singular values. Squaring that matrix again
    and again makes the largest one dominate its Frobenius norm. This takes only matrix
    products, which are much faster on a GPU than computing the singular values.
    """
    # Eight squarings bring the bound to within 0.4% of the largest singular value.
    squarings = 8
    # The smaller of W^T W and W W^T has the same largest eigenvalue.
    if W.shape[-2] < W.shape[-1]:
        W = W.mT
    # Tracking gradients through the squarings would take most of the time of a fit step.
    with torch.no_grad():
        power = W.mT @ W
        log_norm = 0.0
        for squaring in range(squarings):
            # The size is kept apart as a logarithm, so that the powers never overflow.
            size = torch.linalg.matrix_norm(power, keepdim=True)
            power = power / size
            power = power @ power
            log_norm = 2 * (log_norm + size[:, 0, 0].log())
        size = torch.linalg.matrix_norm(power, keepdim=True)
        log_norm = log_norm + size[:, 0, 0].log()
        bounds = torch.exp(log_norm / 2 ** (squarings + 1))
        # This projects on the direction that W stretches the most.
        power = power / size
        projection = power @ power

    # The squared stretch in that direction has the gradient of the squared bound. Adding
    # it and taking it away again gives the bound that gradient and keeps its value.
    stretch = ((W @ projection) * W).sum(dim=(1, 2))
    squared = bounds.square() + stretch - stretch.detach()
    return squared.sqrt()

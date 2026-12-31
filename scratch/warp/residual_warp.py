"""The warp of the transport model until 2026-12-31: residual blocks shrunk to be invertible.

These classes were `NeuralWarp` and `WarpBlock` in `transport/model/neural.py`. They used
`_shrink_factor`, `_start_directions` and `_LIPSCHITZ_LIMIT` from that module, which the
flow's `ResidualBlock` still uses, so those stay there and the imports here do not resolve.
"""

import torch
from torch import nn

from transport.model.neural import _LIPSCHITZ_LIMIT, _shrink_factor, _start_directions  # noqa: F401


class NeuralWarp(nn.Module):
    """A warp of `n_blocks` blocks that deforms the labels of the flow, the same at every time.

    It passes a label through one `WarpBlock` after another, each with `depth` hidden layers
    of width `hidden`. `depth` is at least 1. It starts near the identity, and does not
    change the velocity of the flow.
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
        _start_directions(self)

    def forward(self, XY):
        """Return the new positions `(N, 2)` of positions `XY (N, 2)`."""
        shrink = _shrink_factor(self)
        return XY + shrink * self.network(XY)

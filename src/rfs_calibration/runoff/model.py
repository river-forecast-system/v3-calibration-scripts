"""
The correction of a cell's daily runoff depth d by its area's network:

    h = tanh(x W1 + b1)                    x the 25 inputs (features.py), 16 hidden units
    (m, b) = h W2 + b2                     two outputs
    d' = d M(m) + mu c sigmoid(b)          the corrected depth, never below zero

M is the daily multiplier, exp(m) bounded smoothly between 1/F and B (bound B 3, floor F 20); mu c sigmoid(b) is the
baseflow, at most c (base_cap) times the cell's mean training depth mu. A cell mixing several areas' models takes their
outputs (m, b) by share before M and sigmoid.

An untrained area's outputs are UNTRAINED: no multiplier, and a baseflow of sigmoid(-6), 0.25% of c mu.
"""

import numpy as np
import torch

UNTRAINED = (0.0, -6.0)


def initial_parameters(k: int, hidden: int, n_features: int) -> dict:
    """The starting parameters of k areas: the outputs UNTRAINED, and the same random first layer for every area."""
    generator = torch.Generator().manual_seed(0)
    w1 = torch.randn(n_features, hidden, generator=generator) / np.sqrt(n_features)
    return {'w1': w1.expand(k, -1, -1).clone(), 'b1': torch.zeros(k, hidden), 'w2': torch.zeros(k, hidden, 2),
            'b2': torch.tensor(UNTRAINED).expand(k, -1).clone()}


def to_depth(depth: torch.Tensor, mu: torch.Tensor, out: torch.Tensor, bound: float, floor: float,
             base_cap: float) -> torch.Tensor:
    """(cells, days) corrected depths of (cells, days) depths from the (cells, days, 2) outputs."""
    log_b, log_f = float(np.log(bound)), float(np.log(floor))
    m = torch.where(out[..., 0] >= 0, log_b * torch.tanh(out[..., 0] / log_b), log_f * torch.tanh(out[..., 0] / log_f))
    return depth * torch.exp(m) + mu[:, None] * (base_cap * torch.sigmoid(out[..., 1]))

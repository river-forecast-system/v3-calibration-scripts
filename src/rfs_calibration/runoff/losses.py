"""
Scores of routed discharge against observations that work on any array library: numpy, PyTorch, or another that
follows the Python array API standard. Each function takes (gauges, days) arrays, observed and simulated, with NaN on
the days a gauge has no observation, and returns one value per gauge as an array of the same library. Given torch
tensors the result is a torch tensor, so a loss built from these trains a model with autograd; given numpy arrays it is
a numpy array.

These are the formulas the runoff correction is trained with. They were river_route.losses until river-route 4 removed
it; ``river_route.metrics`` computes the same scores with compiled kernels for fast evaluation of numpy arrays.

Every term follows the same rules, so that a gauge's gradients stay finite:

- days with no observation are set to zero in both series before any arithmetic, and left out of every mean;
- divisions by a mean or a standard deviation are guarded by ``TINY``, and square roots add ``TINY``;
- a gauge whose score is not finite contributes zero to ``Loss``.

``Loss`` adds weighted terms into one loss per gauge, optionally compressed (each term x becomes log(1 + x)), so that a
gauge no model can fit does not outweigh the rest.
"""

from dataclasses import dataclass
from typing import Any

from array_api_compat import array_namespace

__all__ = [
    'TINY',
    'Loss',
    'kge',
    'kge_parts',
    'lower_bound_loss',
    'mean_error',
    'nse_loss',
    'relative_rmse',
    'shape_loss',
    'soft_f1',
]

TINY = 1e-12
type Array = Any  # an array of any array API library, such as a numpy array or a torch tensor


class _Paired:
    """The masked series of a (gauges, days) pair and their means, computed once and shared by every term."""

    def __init__(self, observed: Array, simulated: Array) -> None:
        xp = array_namespace(observed, simulated)
        self.xp = xp
        self.valid = xp.isfinite(observed)
        zero = xp.zeros_like(observed)
        self.o = xp.where(self.valid, observed, zero)
        self.s = xp.where(self.valid, simulated, zero)
        self.n = xp.clip(xp.sum(xp.astype(self.valid, observed.dtype), axis=1), min=1)
        self.mean_o = xp.sum(self.o, axis=1) / self.n
        self.mean_s = xp.sum(self.s, axis=1) / self.n
        self.mean_o_safe = xp.clip(self.mean_o, min=TINY)

    def deviations(self) -> tuple[Array, Array]:
        xp, zero = self.xp, self.xp.zeros_like(self.o)
        do = xp.where(self.valid, self.o - self.mean_o[:, None], zero)
        ds = xp.where(self.valid, self.s - self.mean_s[:, None], zero)
        return do, ds

    def std_and_r(self) -> tuple[Array, Array, Array]:
        xp = self.xp
        do, ds = self.deviations()
        std_o = xp.sqrt(xp.sum(do**2, axis=1) / self.n + TINY)
        std_s = xp.sqrt(xp.sum(ds**2, axis=1) / self.n + TINY)
        r = xp.sum(do * ds, axis=1) / self.n / (std_o * std_s)
        return std_o, std_s, r


def mean_error(observed: Array, simulated: Array) -> Array:
    """(gauges,) the mean error, simulated less observed, over the observed mean."""
    p = _Paired(observed, simulated)
    return (p.mean_s - p.mean_o) / p.mean_o_safe


def relative_rmse(observed: Array, simulated: Array) -> Array:
    """(gauges,) the root mean square error over the observed mean."""
    p = _Paired(observed, simulated)
    return p.xp.sqrt(p.xp.sum((p.s - p.o) ** 2, axis=1) / p.n + TINY) / p.mean_o_safe


def kge_parts(observed: Array, simulated: Array) -> tuple[Array, Array, Array]:
    """(gauges,) each of the Kling-Gupta efficiency's (2012) correlation r, bias ratio β, and variability ratio γ, the
    ratio of the coefficients of variation."""
    p = _Paired(observed, simulated)
    std_o, std_s, r = p.std_and_r()
    beta = p.mean_s / p.mean_o_safe
    gamma = std_s / p.xp.clip(p.mean_s, min=TINY) / (std_o / p.mean_o_safe)
    return r, beta, gamma


def kge(observed: Array, simulated: Array) -> Array:
    """(gauges,) the Kling-Gupta efficiency (2012), 1 at a perfect fit."""
    xp = array_namespace(observed, simulated)
    r, beta, gamma = kge_parts(observed, simulated)
    return 1 - xp.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2 + TINY)


def nse_loss(observed: Array, simulated: Array) -> Array:
    """(gauges,) 1 - NSE: the mean square error over the variance of the observations."""
    p = _Paired(observed, simulated)
    do, _ = p.deviations()
    var_o = p.xp.sum(do**2, axis=1) / p.n
    return p.xp.sum((p.s - p.o) ** 2, axis=1) / p.n / p.xp.clip(var_o, min=TINY)


def shape_loss(observed: Array, simulated: Array) -> Array:
    """(gauges,) the KGE's timing and variability alone, sqrt((r - 1)² + (γ - 1)²): no volume term, for gauges whose
    observed volume is not the river's natural volume."""
    xp = array_namespace(observed, simulated)
    r, _, gamma = kge_parts(observed, simulated)
    return xp.sqrt((r - 1) ** 2 + (gamma - 1) ** 2 + TINY)


def lower_bound_loss(observed: Array, simulated: Array, kge_weight: float = 1.0) -> Array:
    """
    (gauges,) the loss of a gauge whose observed flow is a lower bound of the natural flow, such as one on a losing
    river: only too little water is penalized, |ME| and RMSE of the shortfall over the observed mean, plus kge_weight
    times the KGE with its volume term only below 1.
    """
    p = _Paired(observed, simulated)
    xp = p.xp
    std_o, std_s, r = p.std_and_r()
    gamma = std_s / xp.clip(p.mean_s, min=TINY) / (std_o / p.mean_o_safe)
    short = xp.where(p.valid, xp.clip(p.o - p.s, min=0.0), xp.zeros_like(p.o))
    beta = p.mean_s / p.mean_o_safe
    return (
        xp.clip(p.mean_o - p.mean_s, min=0.0) / p.mean_o_safe
        + xp.sqrt(xp.sum(short**2, axis=1) / p.n + TINY) / p.mean_o_safe
        + kge_weight * xp.sqrt((r - 1) ** 2 + xp.clip(1 - beta, min=0.0) ** 2 + (gamma - 1) ** 2 + TINY)
    )


def soft_f1(observed: Array, simulated: Array, threshold: Array, softness: float = 0.1) -> Array:
    """
    (gauges,) a smooth F1 score of the days above each gauge's threshold. An observed day is an event or not, and a
    simulated day is sigmoid((q - threshold) / (softness threshold)) of an event, so a flow 10% above the threshold
    counts 0.73 of an event and the score has a gradient. A gauge with no observed event scores 1.

    Args:
        threshold: (gauges,) the flow above which a day is an event, in the units of the flows
    """
    xp = array_namespace(observed, simulated, threshold)
    valid = xp.isfinite(observed)
    t = threshold[:, None]
    zero = xp.zeros_like(observed)
    event = (xp.where(valid, observed, zero) > t) & valid
    z = (simulated - t) / (softness * xp.clip(t, min=TINY))
    p = xp.where(valid, 1 / (1 + xp.exp(-z)), zero)
    event_f = xp.astype(event, observed.dtype)
    tp = xp.sum(p * event_f, axis=1)
    fp = xp.sum(p * (1 - event_f), axis=1)
    fn = xp.sum((1 - p) * event_f, axis=1)
    f1 = 2 * tp / (2 * tp + fp + fn + TINY)
    return xp.where(xp.any(event, axis=1), f1, xp.ones_like(f1))


@dataclass(frozen=True)
class Loss:
    """
    A loss per gauge of weighted terms, each zero weight left out:

        |ME| + RMSE (each over the observed mean, with me and rmse weights) + kge (1 - KGE) + nse (1 - NSE)
        + events (1 - soft F1 above each gauge's threshold)

    With compressed each term x is log(1 + x), so a term's pull falls as 1 / (1 + x). A gauge whose loss is not finite
    contributes zero rather than its NaN reaching every parameter. The runoff correction's training loss is
    Loss(kge=1, compressed=...) with its event weight.
    """

    me: float = 1.0
    rmse: float = 1.0
    kge: float = 0.0
    nse: float = 0.0
    events: float = 0.0
    compressed: bool = False

    def __call__(self, observed: Array, simulated: Array, threshold: Array | None = None) -> Array:
        """(gauges,) the loss of each gauge."""
        xp = array_namespace(observed, simulated)

        def squash(x: Array) -> Array:
            return xp.log1p(x) if self.compressed else x

        loss = xp.zeros_like(observed[:, 0])
        if self.me:
            loss = loss + self.me * squash(xp.abs(mean_error(observed, simulated)))
        if self.rmse:
            loss = loss + self.rmse * squash(relative_rmse(observed, simulated))
        if self.kge:
            loss = loss + self.kge * squash(1 - kge(observed, simulated))
        if self.nse:
            loss = loss + self.nse * squash(nse_loss(observed, simulated))
        if self.events:
            if threshold is None:
                raise ValueError('a loss with an events term needs each gauge threshold')
            loss = loss + self.events * (1 - soft_f1(observed, simulated, threshold))
        return xp.where(xp.isfinite(loss), loss, xp.zeros_like(loss))

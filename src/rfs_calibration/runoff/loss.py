"""
The training loss of a gauge, on (gauges, days) tensors of observed and routed discharge over the training days, NaN
where a gauge has no observation:

    loss = |ME| + RMSE + (1 - KGE) + w (1 - soft F1)

    ME, RMSE    the mean error and root mean square error, each over the observed mean
    KGE         the Kling-Gupta efficiency (2012): 1 - sqrt((r - 1)² + (β - 1)² + (γ - 1)²), r the correlation, β the
                ratio of means, γ the ratio of coefficients of variation
    soft F1     the F1 score of the days above the gauge's threshold (the 95th percentile of its observed training
                days), a simulated day counting sigmoid((q - t) / (0.1 t)) of an event so the score has a gradient; 1
                for a gauge with no observed event
    w           the event weight, 2

Days with no observation are zero in both series before any arithmetic and left out of every mean; divisions are
guarded by TINY, and a gauge whose loss is not finite contributes zero. An area's loss is the mean of its gauges'.
Each term computes its own means, the order of operations the production models were trained with.
"""

import torch

TINY = 1e-12


def paired(observed: torch.Tensor, simulated: torch.Tensor) -> tuple:
    """The masked series, their day counts, and their means."""
    valid = torch.isfinite(observed)
    zero = torch.zeros_like(observed)
    o, s = torch.where(valid, observed, zero), torch.where(valid, simulated, zero)
    n = torch.clip(torch.sum(valid.to(observed.dtype), dim=1), min=1)
    mean_o, mean_s = torch.sum(o, dim=1) / n, torch.sum(s, dim=1) / n
    return valid, o, s, n, mean_o, mean_s, torch.clip(mean_o, min=TINY)


def mean_error(observed: torch.Tensor, simulated: torch.Tensor) -> torch.Tensor:
    _, _, _, _, mean_o, mean_s, mean_o_safe = paired(observed, simulated)
    return (mean_s - mean_o) / mean_o_safe


def relative_rmse(observed: torch.Tensor, simulated: torch.Tensor) -> torch.Tensor:
    _, o, s, n, _, _, mean_o_safe = paired(observed, simulated)
    return torch.sqrt(torch.sum((s - o) ** 2, dim=1) / n + TINY) / mean_o_safe


def kge(observed: torch.Tensor, simulated: torch.Tensor) -> torch.Tensor:
    valid, o, s, n, mean_o, mean_s, mean_o_safe = paired(observed, simulated)
    zero = torch.zeros_like(o)
    do, ds = torch.where(valid, o - mean_o[:, None], zero), torch.where(valid, s - mean_s[:, None], zero)
    std_o = torch.sqrt(torch.sum(do**2, dim=1) / n + TINY)
    std_s = torch.sqrt(torch.sum(ds**2, dim=1) / n + TINY)
    r = torch.sum(do * ds, dim=1) / n / (std_o * std_s)
    beta = mean_s / mean_o_safe
    gamma = std_s / torch.clip(mean_s, min=TINY) / (std_o / mean_o_safe)
    return 1 - torch.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2 + TINY)


def soft_f1(observed: torch.Tensor, simulated: torch.Tensor, threshold: torch.Tensor,
            softness: float = 0.1) -> torch.Tensor:
    """(gauges,) the smooth F1 of the days above each gauge's threshold."""
    valid = torch.isfinite(observed)
    t = threshold[:, None]
    zero = torch.zeros_like(observed)
    event = (torch.where(valid, observed, zero) > t) & valid
    z = (simulated - t) / (softness * torch.clip(t, min=TINY))
    p = torch.where(valid, 1 / (1 + torch.exp(-z)), zero)
    event_f = event.to(observed.dtype)
    tp, fp, fn = torch.sum(p * event_f, dim=1), torch.sum(p * (1 - event_f), dim=1), torch.sum((1 - p) * event_f, dim=1)
    f1 = 2 * tp / (2 * tp + fp + fn + TINY)
    return torch.where(torch.any(event, dim=1), f1, torch.ones_like(f1))


def gauge_loss(observed: torch.Tensor, simulated: torch.Tensor, event_weight: float,
               threshold: torch.Tensor) -> torch.Tensor:
    """(gauges,) the loss of each gauge; threshold (gauges,) is each gauge's event flow."""
    loss = torch.zeros_like(observed[:, 0])
    loss = loss + torch.abs(mean_error(observed, simulated))
    loss = loss + relative_rmse(observed, simulated)
    loss = loss + (1 - kge(observed, simulated))
    loss = loss + event_weight * (1 - soft_f1(observed, simulated, threshold))
    return torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))

"""
The scores of routed discharge at every gauge, raw and corrected, over the train and test periods.

Continuous (score):  KGE (2012) and its r, β and γ, NSE, the mean error and RMSE over the observed mean; on a gauge's
                     observed days, with at least 365 of them.

Events (event_counts): every day at a gauge is an event or not, flow above the 90th, 95th or 99th percentile of its
observed training days, or above the 2- to 50-year flood of a Gumbel fit (by moments) of the annual maxima of its
training years (with at least 10 complete years). The simulation's events are counted against two thresholds:

    obs   the observed threshold: is the magnitude right (a bias shows as too many or too few events)
    own   the simulation's own threshold over the same days: does it find the events, as a flood system that sets its
          warning levels on its own model climate does

Per gauge, runoff, period, event and tolerance: hits a (TP), false alarms b (FP), misses c (FN), correct negatives d
(TN). Tolerance 0 counts the same day; tolerance 1 a day either side. Pooled over gauges, contingency_scores gives POD
a/(a+c), FAR b/(a+b), CSI a/(a+b+c), frequency bias (a+b)/(a+c), and ETS (a-ar)/(a+b+c-ar), ar = (a+b)(a+c)/n.
"""

import numpy as np
import pandas as pd

from rfs_calibration.runoff.config import DAYS, period_masks

QUANTILES = {'q90': 0.9, 'q95': 0.95, 'q99': 0.99}
RETURN_PERIODS = (2, 5, 10, 25, 50)
MIN_YEARS = 10


def score(observed: np.ndarray, simulated: np.ndarray) -> dict:
    k = np.isfinite(observed) & np.isfinite(simulated)
    o, s = observed[k], simulated[k]
    if o.size < 365 or o.mean() <= 0 or o.std() == 0 or s.std() == 0 or s.mean() <= 0:
        return {}
    r = float(np.corrcoef(o, s)[0, 1])
    beta, gamma = s.mean() / o.mean(), (s.std() / s.mean()) / (o.std() / o.mean())
    return {'n': int(o.size), 'kge': 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2), 'r': r,
            'beta': beta, 'gamma': gamma, 'nse': 1 - ((s - o) ** 2).mean() / o.var(),
            'me_n': (s.mean() - o.mean()) / o.mean(), 'rmse_n': np.sqrt(((s - o) ** 2).mean()) / o.mean()}


def gumbel_floods(series: np.ndarray, years: np.ndarray, train: np.ndarray, valid: np.ndarray) -> dict | None:
    """{'rpT': the T-year flood} from the annual maxima of the training years with at least 300 valid days."""
    maxima = []
    for year in np.unique(years[train]):
        m = train & valid & (years == year)
        if m.sum() >= 300:
            maxima.append(series[m].max())
    if len(maxima) < MIN_YEARS:
        return None
    maxima = np.asarray(maxima)
    scale = np.sqrt(6) / np.pi * maxima.std(ddof=1)
    location = maxima.mean() - 0.5772156649 * scale
    return {f'rp{T}': location - scale * np.log(-np.log(1 - 1 / T)) for T in RETURN_PERIODS}


def within_a_day(e: np.ndarray) -> np.ndarray:
    out = e.copy()
    out[1:] |= e[:-1]
    out[:-1] |= e[1:]
    return out


def event_counts(gid: int, observed: np.ndarray, flows: dict) -> list[dict]:
    """The contingency counts of one gauge: observed (days,), flows {runoff: (days,)}."""
    masks = period_masks()
    train = masks['train']
    o_train = observed[train]
    o_train = o_train[np.isfinite(o_train)]
    if o_train.size < 730:
        return []
    obs_q = {e: np.quantile(o_train, q) for e, q in QUANTILES.items()}
    years = DAYS.year.to_numpy()
    valid = np.isfinite(observed)
    obs_rp = gumbel_floods(np.where(valid, observed, 0.0), years, train, valid)
    if obs_rp:
        obs_q.update(obs_rp)
    rows = []
    for runoff, sim in flows.items():
        sim = np.asarray(sim, dtype=np.float64)
        own_q = {e: np.quantile(sim[train & valid], q) for e, q in QUANTILES.items()}
        if obs_rp:
            own_q.update(gumbel_floods(sim, years, train, valid) or {})
        for period, period_mask in masks.items():
            mask = period_mask & valid
            if mask.sum() < 365:
                continue
            for e in [k for k in obs_q if k in own_q]:
                eo = mask & (np.where(valid, observed, -np.inf) > obs_q[e])
                for kind, t in (('obs', obs_q[e]), ('own', own_q[e])):
                    es = mask & (sim > t)
                    base = {'gid': int(gid), 'runoff': runoff, 'period': period, 'event': e, 'threshold': kind}
                    a, b, c = (es & eo).sum(), (es & ~eo).sum(), (~es & eo).sum()
                    rows.append({**base, 'tolerance': 0, 'a': int(a), 'b': int(b), 'c': int(c),
                                 'd': int(mask.sum() - a - b - c)})
                    near_s, near_o = within_a_day(es), within_a_day(eo)
                    a1, c1, b1 = (eo & near_s).sum(), (eo & ~near_s).sum(), (es & ~near_o).sum()
                    rows.append({**base, 'tolerance': 1, 'a': int(a1), 'b': int(b1), 'c': int(c1),
                                 'd': int(max(mask.sum() - a1 - b1 - c1, 0))})
    return rows


def contingency_scores(counts: pd.DataFrame) -> pd.DataFrame:
    """POD, FAR, CSI, frequency bias and ETS of counts (columns a, b, c, d), row by row; pool first by summing."""
    a, b, c, d = (counts[k].astype(float) for k in 'abcd')
    ar = (a + b) * (a + c) / (a + b + c + d)
    with np.errstate(divide='ignore', invalid='ignore'):
        return counts.assign(POD=a / (a + c), FAR=b / (a + b), CSI=a / (a + b + c), bias=(a + b) / (a + c),
                             ETS=(a - ar) / (a + b + c - ar))

"""
The features of the runoff correction and its numpy-only application, ported from the prototype's correction.py.

A fitted run is exported once to correction.npz, the parameters of every cell (its area's, or the global set) and each
cell's mean training depth mu, and applied to ERA5 depths of any period:

    params = load('correction.npz')
    corrected_daily = apply_daily(params, daily_depth, days)            # (cells, days) m/day
    corrected_hourly = apply_hourly(params, hourly_depth, hours)        # (cells, hours) m/hour, daily mass of the above

The daily correction reads up to max(n_taps, 90) days before each day, so a period should start with that much ERA5
before the first day wanted. Where there is none, before the earliest year of forcings, the last HISTORY_DAYS days of
that year stand in for the year before it (first_year_history): January 1950 reads October to December 1950. Training
and apply_production both do this; lagged and trailing_mean themselves still repeat the first day of what they are
given, which the history keeps out of every day used.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 4, 5, 6, 7)
MEANS = (14, 30, 90)
HISTORY_DAYS = 90  # the most days before a day its features read: the longest trailing mean


def first_year_history(depth: np.ndarray, days: pd.DatetimeIndex, n: int = HISTORY_DAYS) -> np.ndarray:
    """(cells, n) the last n days of the first calendar year of a (cells, days) series, which stand in for the n days
    before the series begins when the forcings start there: January 1950 reads October to December 1950."""
    in_first = int((days.year == days[0].year).sum())
    if days[0] != pd.Timestamp(days[0].year, 1, 1) or in_first < n:
        raise ValueError(f'the series must start on 1 January and hold at least {n} days of its first year')
    return depth[:, in_first - n:in_first]


def doy_harmonics(days: pd.DatetimeIndex, n: int = 2) -> np.ndarray:
    angle = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365.25
    return np.stack([f(k * angle) for k in range(1, n + 1) for f in (np.sin, np.cos)], axis=1)


def lagged(depth: np.ndarray, lag: int) -> np.ndarray:
    if lag == 0:
        return depth
    return np.concatenate([np.repeat(depth[:, :1], lag, axis=1), depth[:, :-lag]], axis=1)


def trailing_mean(depth: np.ndarray, window: int) -> np.ndarray:
    padded = np.concatenate([np.repeat(depth[:, :1], window, axis=1), depth], axis=1)
    cumulative = np.cumsum(padded, axis=1)
    return (cumulative[:, window:] - cumulative[:, :-window]) / window


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0, x)


def load(path: str | Path) -> dict:
    return dict(np.load(path, allow_pickle=False))


def apply_daily(params: dict, depth: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """(cells, days) corrected daily depth of (cells, days) ERA5 daily depth, in the same unit."""
    depth = np.asarray(depth, dtype=np.float64)
    model = str(params['model'])
    if model in ('seasonal', 'filter'):
        basis = np.concatenate([np.ones((len(days), 1)), doy_harmonics(days)], axis=1)
        scale = np.exp(params['a'] @ basis.T)  # (cells, days)
        if model == 'seasonal':
            return depth * scale
        weights = params['w']  # (cells, taps)
        filtered = sum(weights[:, k : k + 1] * lagged(depth, k) for k in range(weights.shape[1]))
        return filtered * scale
    mu = params['mu']
    scaled = depth / mu[:, None]
    runoff = np.stack([lagged(scaled, k) for k in LAGS] + [trailing_mean(scaled, w) for w in MEANS], axis=2)
    runoff = np.log1p(np.maximum(runoff, -0.99))
    time_of_year = np.concatenate([doy_harmonics(days, 1), np.eye(12)[days.month.to_numpy() - 1]], axis=1)
    x = np.concatenate([runoff, np.broadcast_to(time_of_year, (depth.shape[0], *time_of_year.shape))], axis=2)
    x = x[:, :, :params['w1'].shape[1]]  # 13 inputs for a model trained without the one-hot month
    h = np.tanh(np.einsum('ctf,cfh->cth', x, params['w1']) + params['b1'][:, None, :])
    out = np.einsum('cth,cho->cto', h, params['w2']) + params['b2'][:, None, :]
    bound, base_cap = float(params.get('bound', 0.0)), float(params.get('base_cap', 0.0))
    floor = float(params.get('floor', 0.0)) or bound
    m0 = out[..., 0]
    if bound > 1:  # the multiplier between 1/floor and bound
        m0 = np.where(m0 >= 0, np.log(bound) * np.tanh(m0 / np.log(bound)), np.log(floor) * np.tanh(m0 / np.log(floor)))
    base = base_cap / (1 + np.exp(-out[..., 1])) if base_cap else softplus(out[..., 1])
    return depth * np.exp(m0) + mu[:, None] * base


def apply_hourly(params: dict, depth: np.ndarray, hours: pd.DatetimeIndex) -> np.ndarray:
    """
    (cells, hours) corrected hourly depth of whole UTC days of (cells, hours) ERA5 hourly depth: each day's hours scaled
    by the day's corrected over ERA5 depth, so each day keeps its corrected mass and its hourly shape, and a day of no
    ERA5 runoff that is given some spreads it evenly over its hours.
    """
    n_cells, n_hours = depth.shape
    if n_hours % 24 or hours[0] != hours[0].normalize():
        raise ValueError('hourly depths must be whole UTC days starting at 00:00')
    by_day = depth.reshape(n_cells, -1, 24)
    daily = by_day.sum(axis=2, dtype=np.float64)
    corrected = apply_daily(params, daily, pd.DatetimeIndex(hours[::24]).normalize())
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(daily > 0, corrected / daily, 0.0)
    spread = np.where(daily > 0, 0.0, corrected / 24)
    return (by_day * ratio[..., None] + spread[..., None]).reshape(n_cells, n_hours).astype(depth.dtype)


def export(run: Path) -> Path:
    """Write run/correction.npz: every cell's parameters from the run's torch state."""
    import torch

    args = json.loads((run / 'args.json').read_text())
    state = {k: v.numpy() for k, v in torch.load(run / 'model.pt').items()}
    areas = np.load(run / 'areas.npz')
    owner = areas['cell_owner'] if args['sharing'] == 'area' else np.zeros_like(areas['cell_owner'])
    params = {'model': np.array(args['model']), 'mu': areas['mu']}
    if args['model'] in ('seasonal', 'filter'):
        params['a'] = state['a'][owner]
    if args['model'] == 'filter':
        theta = state['theta'][owner]
        w = np.exp(theta - theta.max(axis=1, keepdims=True))
        params['w'] = w / w.sum(axis=1, keepdims=True)
    if args['model'] == 'mlp':
        params.update({k: state[k][owner] for k in ('w1', 'b1', 'w2', 'b2')})
    path = run / 'correction.npz'
    np.savez(path, **params)
    return path

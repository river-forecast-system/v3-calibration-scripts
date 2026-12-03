"""
The inputs of the correction's network, the same in training and in production: for each cell and day,

    runoff (11)    log1p(d / mu) of the cell's daily depth d over its mean training depth mu, at lags of 0 to 7 days,
                   and of its trailing means over 14, 30 and 90 days
    time (14)      sin and cos of the day of year, and the one-hot month

Lags and means read up to HISTORY_DAYS days before a day. Where the forcings have nothing before the first day, the last
HISTORY_DAYS days of the first year stand in for the days before it (first_year_history).
"""

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 3, 4, 5, 6, 7)
MEANS = (14, 30, 90)
HISTORY_DAYS = 90  # the most days before a day its inputs read: the longest trailing mean
N_RUNOFF = len(LAGS) + len(MEANS)
N_TIME = 2 + 12
N_FEATURES = N_RUNOFF + N_TIME


def first_year_history(depth: np.ndarray, days: pd.DatetimeIndex, n: int = HISTORY_DAYS) -> np.ndarray:
    """(cells, n) the last n days of the first calendar year of a (cells, days) series starting 1 January, which stand
    in for the n days before it: January 1950 reads October to December 1950."""
    in_first = int((days.year == days[0].year).sum())
    if days[0] != pd.Timestamp(days[0].year, 1, 1) or in_first < n:
        raise ValueError(f'the series must start on 1 January and hold at least {n} days of its first year')
    return depth[:, in_first - n:in_first]


def lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """(cells, days) x lag days before, the first day repeated before the series begins."""
    return x if lag == 0 else np.concatenate([np.repeat(x[:, :1], lag, axis=1), x[:, :-lag]], axis=1)


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """(cells, days) the mean of x over each day and the window - 1 days before it."""
    cumulative = np.cumsum(np.concatenate([np.repeat(x[:, :1], window, axis=1), x], axis=1), axis=1)
    return (cumulative[:, window:] - cumulative[:, :-window]) / window


def runoff_features(depth: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(cells, days, 11) float32 runoff inputs of (cells, days) depths of cells of mean depth mu. A day's inputs are
    complete only HISTORY_DAYS days into the series."""
    scaled = np.asarray(depth, dtype=np.float32) / np.asarray(mu, dtype=np.float32)[:, None]
    stacked = np.stack([lagged(scaled, k) for k in LAGS] + [trailing_mean(scaled, w) for w in MEANS], axis=2)
    return np.log1p(np.maximum(stacked, -0.99)).astype(np.float32)


def time_features(days: pd.DatetimeIndex) -> np.ndarray:
    """(days, 14) float32: sin and cos of the day of year, and the one-hot month."""
    angle = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365.25
    month = np.eye(12)[days.month.to_numpy() - 1]
    return np.concatenate([np.sin(angle)[:, None], np.cos(angle)[:, None], month], axis=1).astype(np.float32)

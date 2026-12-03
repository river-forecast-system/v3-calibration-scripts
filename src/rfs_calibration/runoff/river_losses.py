"""
Losing rivers: rivers whose gauges see less water than the gauges upstream of them, modelled as a loss in the routing,
not in the runoff, so the corrected runoff stays the land's. A losing gauge's river gives up

    L(t) = min(p(t) Q(t), cap),    p(t) = sigmoid(a + b cos(2π doy / 365.25) + c sin(2π doy / 365.25))

of the flow Q(t) reaching it: a share that varies through the year, at most cap.

1. Before any training, from the gauges alone (find_losing_gauges, once per work folder): every reach between nested
   fitted gauges and what it loses (losses/reaches.parquet), and the gauges that may lose water
   (losses/enabled.parquet):
   those observing less than the fitted gauges directly above them, and those whose reach loses at least a tenth of
   what the gauges above observed, whatever the runoff between, over at least a year.
2. In each basin, before its correction trains (fit_basin_losses): each enabled gauge's p and cap, fitted to its
   observed flow from the natural flow reaching it (the gauges directly upstream, observed and routed down, plus the
   raw runoff of the cells between), kept only where the loss explains enough of the difference.
3. The kept losses are spread along each gauge's reach (losses_of): in training a losing gauge compares its flow less L
   with the observation, and every gauge below receives the routed flow with every loss taken; in production
   river-route takes the same losses at every routing step (production.export_river_losses).
"""

import bisect
import logging

import numpy as np
import pandas as pd
import scipy.fft
import scipy.optimize

from rfs_calibration.runoff.basins import BasinInputs
from rfs_calibration.runoff.config import DAYS, Paths, period_masks, training_days
from rfs_calibration.runoff.inputs import RUNOFF
from rfs_calibration.runoff.responses import point_responses, routed_cells

logger = logging.getLogger(__name__)
YEAR = 2 * np.pi * DAYS.dayofyear.to_numpy() / 365.25
HARMONICS = np.stack([np.ones(len(DAYS)), np.cos(YEAR), np.sin(YEAR)], axis=1)  # (days, 3)
MIN_DAYS = 365  # the training days a reach's gauges observe together to be compared


# ------------------------------------------------------------------------------------------------ from the gauges
def find_losing_gauges(paths: Paths) -> None:
    """losses/reaches.parquet, then losses/marked_losing.parquet and losses/enabled.parquet, each unless it exists."""
    paths.losses.mkdir(parents=True, exist_ok=True)
    if not (paths.losses / 'reaches.parquet').exists():
        reaches(paths).to_parquet(paths.losses / 'reaches.parquet')
    table = pd.read_parquet(paths.losses / 'reaches.parquet')
    if not (paths.losses / 'marked_losing.parquet').exists():
        marked = table.loc[table['obs_down'] < table['obs_up'], ['gid', 'obs_up', 'obs_down']]
        marked.reset_index(drop=True).to_parquet(paths.losses / 'marked_losing.parquet')
    if not (paths.losses / 'enabled.parquet').exists():
        marked = set(pd.read_parquet(paths.losses / 'marked_losing.parquet')['gid'].astype(int))
        lose_a_tenth = set(table.loc[(table['lost_min_frac'] >= 0.1) & (table['days'] >= MIN_DAYS), 'gid'].astype(int))
        pd.DataFrame({'gid': sorted(marked | lose_a_tenth)}).to_parquet(paths.losses / 'enabled.parquet')
    logger.info(f'{len(pd.read_parquet(paths.losses / "enabled.parquet"))} gauges may lose water')


def river_flows(paths: Paths, train: np.ndarray) -> np.ndarray:
    """(rivers,) each river's raw training-mean inflow, m³/s: its cells' mean depth times its area of each cell."""
    runoff = np.load(paths.inputs / RUNOFF, mmap_mode='r')
    days = np.flatnonzero(train)
    mean = np.zeros(runoff.shape[0])
    for i in range(0, runoff.shape[0], 4096):
        mean[i:i + 4096] = np.asarray(runoff[i:i + 4096][:, days], dtype=np.float64).mean(axis=1)
    w = np.load(paths.inputs / 'river_weights.npz')
    river = np.repeat(np.arange(w['indptr'].size - 1), np.diff(w['indptr']))
    return np.bincount(river, weights=w['weight'] * mean[w['cell']], minlength=w['indptr'].size - 1) / 86400


def immediate_upstream(rows: np.ndarray, lo: np.ndarray) -> list[list[int]]:
    """For each gauge (sorted by row), the gauges directly upstream of it: inside its range of rows and not inside
    another such gauge's range."""
    ups = []
    for i in range(rows.size):
        first = bisect.bisect_left(rows, lo[i])
        found, floor = [], np.inf
        for j in range(i - 1, first - 1, -1):  # highest row first: the largest subtree is met first
            if rows[j] == rows[i]:
                continue
            if rows[j] < floor:
                found.append(j)
                floor = lo[j]
        ups.append(found)
    return ups


def reaches(paths: Paths) -> pd.DataFrame:
    """
    Every reach from one or more fitted gauges (up) to the next fitted gauge downstream (down), over the training days
    all of them observed: their mean flows, the raw runoff between them, and lost_min, the least the reach loses
    whatever the runoff between (the up gauges' flow less the down gauge's, at least 0), with lost_min_frac its share
    of the water reaching the down gauge. Days over 1 m³/s per km² are dropped as fill values.
    """
    train = period_masks()['train']
    upstream_count = pd.read_parquet(paths.network, columns=['upstreamCount'])['upstreamCount'].to_numpy()
    cumulative = np.concatenate([[0.0], np.cumsum(river_flows(paths, train))])
    gauges = pd.read_parquet(paths.inputs / 'gauges.parquet')
    observed = np.load(paths.inputs / 'observed.npy', mmap_mode='r')
    fitted = gauges[gauges.fitted].reset_index().rename(columns={'index': 'obs_row'}).sort_values('row', kind='stable')
    rows = fitted['row'].to_numpy()
    lo = rows - upstream_count[rows]
    raw = cumulative[rows + 1] - cumulative[lo]
    days = np.flatnonzero(train)
    out = []
    for i, up in enumerate(immediate_upstream(rows, lo)):
        if not up:
            continue
        d = fitted.iloc[i]
        obs_d = np.asarray(observed[d.obs_row, days], dtype=np.float64)
        obs_u = np.asarray(observed[fitted['obs_row'].to_numpy()[up]][:, days], dtype=np.float64)
        obs_d[obs_d > d.model_km2] = np.nan
        obs_u[obs_u > fitted['model_km2'].to_numpy()[up][:, None]] = np.nan
        common = np.isfinite(obs_d) & np.isfinite(obs_u).all(axis=0)
        if common.sum() < MIN_DAYS:
            continue
        q_d, q_u = obs_d[common].mean(), obs_u[:, common].sum(axis=0).mean()
        between = raw[i] - raw[up].sum()
        out.append({'gid': int(d.gid), 'up_gids': fitted['gid'].to_numpy()[up].tolist(), 'days': int(common.sum()),
                    'obs_down': q_d, 'obs_up': q_u, 'raw_between': float(between), 'lost_min': max(0.0, q_u - q_d)})
    table = pd.DataFrame(out)
    table['lost_min_frac'] = table['lost_min'] / (table['obs_up'] + table['raw_between'].clip(lower=0))
    return table


# ---------------------------------------------------------------------------------------------------- per basin
def fraction(coef: np.ndarray) -> np.ndarray:
    """(days,) the share of the flow lost on each day."""
    return 1 / (1 + np.exp(-HARMONICS @ coef))


def route_series(h: np.ndarray, series: np.ndarray, n_fft: int) -> np.ndarray:
    """(gauges, days) a flow series (m³/s) taken at a river, as it arrives at the gauges of responses h."""
    spectrum = scipy.fft.rfft(series * 86400, n=n_fft)  # m³ a day on one m²: a depth of that many m
    return scipy.fft.irfft(scipy.fft.rfft(h, n=n_fft, axis=1) * spectrum[None, :], n=n_fft, axis=1)[:, :len(DAYS)]


def fit_reach(natural: np.ndarray, observed: np.ndarray, days: np.ndarray) -> dict:
    """p's coefficients and the cap that best turn the natural flow into the observed one over the days, on weekly
    means (the timing within a week is the routing's, not the loss's), as relative squared error."""
    weeks = days[: (days.size // 7) * 7].reshape(-1, 7)
    nat, obs = natural[weeks].mean(axis=1), observed[weeks].mean(axis=1)
    harm = HARMONICS[weeks].mean(axis=1)
    scale = max(obs.mean(), 1e-6)

    def error(x):
        p = 1 / (1 + np.exp(-harm @ x[:3]))
        return np.mean(((nat - np.minimum(p * nat, np.exp(x[3])) - obs) / scale) ** 2)

    best = None
    for a in (-3.0, 0.0, 3.0):
        for cap in (np.quantile(nat, 0.5), nat.max() * 2):
            x0 = np.array([a, 0.0, 0.0, np.log(max(cap, 1e-6))])
            res = scipy.optimize.minimize(error, x0, method='L-BFGS-B',
                                          bounds=[(-8, 8), (-6, 6), (-6, 6), (np.log(1e-4), np.log(nat.max() * 4 + 1))])
            if best is None or res.fun < best.fun:
                best = res
    a, b, c, log_cap = best.x
    p = 1 / (1 + np.exp(-harm @ best.x[:3]))
    return {'a': a, 'b': b, 'c': c, 'cap': float(np.exp(log_cap)), 'error': float(best.fun),
            'error_none': float(np.mean(((nat - obs) / scale) ** 2)),
            'lost_m3s': float(np.minimum(p * nat, np.exp(log_cap)).mean()), 'natural_m3s': float(nat.mean())}


def fit_basin_losses(paths: Paths, inputs: BasinInputs, responses, train_all: bool) -> pd.DataFrame:
    """Each enabled gauge's p and cap, fitted on the training days. A gauge is kept only with a gauge upstream, two
    years observed with them, raw runoff between them under half the flow, and a loss that lowers the weekly error by a
    fifth and is at least 2% of the flow."""
    cells_of, h_of, _ = responses
    gauges = inputs.gauges
    lrow = gauges['lrow'].to_numpy()
    gid_index = {int(g): i for i, g in enumerate(gauges['gid'])}
    table = pd.read_parquet(paths.losses / 'reaches.parquet').set_index('gid')
    enabled = set(pd.read_parquet(paths.losses / 'enabled.parquet')['gid'].astype(int))
    candidates = [i for i, g in enumerate(gauges['gid'])
                  if int(g) in enabled and gauges['fitted'].iloc[i] and int(g) in table.index]
    if not candidates:
        return pd.DataFrame(columns=['gid', 'lrow', 'kept'])
    ups = {i: [gid_index[int(u)] for u in table.loc[int(gauges['gid'].iloc[i]), 'up_gids'] if int(u) in gid_index]
           for i in candidates}
    n_lags = next(x.shape[1] for x in h_of if x.size)
    n_fft = scipy.fft.next_fast_len(len(DAYS) + n_lags)
    points = point_responses(inputs, sorted({int(lrow[u]) for i in candidates for u in ups[i]}), n_lags)
    fit_days = training_days(train_all)
    raw_spectra = None
    rows = []
    for i in candidates:
        record = {'gid': int(gauges['gid'].iloc[i]), 'lrow': int(lrow[i]), 'up_rows': [int(lrow[u]) for u in ups[i]]}
        if not ups[i]:
            rows.append({**record, 'kept': False, 'why': 'no gauge upstream'})
            continue
        natural = np.zeros(len(DAYS))
        valid = np.isfinite(inputs.observed[i])
        for u in ups[i]:
            below, h = points[int(lrow[u])]
            valid &= np.isfinite(inputs.observed[u])
            natural += route_series(h[np.flatnonzero(below == i)], np.nan_to_num(inputs.observed[u]), n_fft)[0]
        local = ~np.isin(cells_of[i], np.unique(np.concatenate([cells_of[u] for u in ups[i]])))
        if raw_spectra is None:
            raw_spectra = scipy.fft.rfft(inputs.depth, n=n_fft, axis=1)
        between = routed_cells(h_of[i][local], raw_spectra, cells_of[i][local], n_fft, len(DAYS))
        natural += between
        days = np.flatnonzero(valid & fit_days)
        between_share = float(between[days].mean() / max(natural[days].mean(), 1e-9)) if days.size else np.nan
        if days.size < 730:
            rows.append({**record, 'kept': False, 'why': 'under two years with every gauge observed'})
            continue
        if between_share > 0.5:  # the loss would mostly measure the runoff's error between the gauges
            rows.append({**record, 'kept': False, 'why': 'runoff between the gauges over half the flow'})
            continue
        fit = fit_reach(natural, inputs.observed[i], days)
        kept = fit['error'] < 0.8 * fit['error_none'] and fit['lost_m3s'] > 0.02 * fit['natural_m3s']
        rows.append({**record, **fit, 'kept': kept, 'why': '' if kept else 'the loss explains too little'})
    return pd.DataFrame(rows)


def losses_of(table: pd.DataFrame, inputs: BasinInputs) -> tuple[dict, dict, dict]:
    """
    The kept losses spread along their reaches. A gauge's reach is the main stem from the gauges directly upstream of
    it down to its own river; each river of it gives up a share w of the loss by its share of the reach's Muskingum k,
    1 - (1 - p)^w of its flow and at most w cap, so the shares compound to p of the flow through the reach and add up
    to at most cap. Returns {river row: (p (days,), cap, w, (a, b, c))} for the routing, {gauge row: (p, cap)} for
    training (the reach's loss taken at its gauge), and {gauge row: [river rows]}.
    """
    k = inputs.network['muskingumK'].to_numpy(dtype=float)
    per_river, per_gauge, reach_rows = {}, {}, {}
    for _, r in table[table['kept'] == True].drop_duplicates('lrow').iterrows():  # noqa: E712
        coefficients = np.array([r['a'], r['b'], r['c']], dtype=float)
        g, p = int(r['lrow']), fraction(coefficients).astype(np.float32)
        rivers = {g}
        for u in r['up_rows']:
            x, path = int(inputs.next_local[int(u)]), []
            while 0 <= x < g:
                path.append(x)
                x = int(inputs.next_local[x])
            if x == g:  # the path from the gauge above reaches this gauge
                rivers.update(path)
        rivers = sorted(rivers)
        w = k[rivers] / k[rivers].sum() if k[rivers].sum() > 0 else np.full(len(rivers), 1 / len(rivers))
        for river, share in zip(rivers, w, strict=True):
            per_river[river] = (p, float(r['cap']), float(share), coefficients)
        per_gauge[g] = (p, float(r['cap']))
        reach_rows[g] = rivers
    return per_river, per_gauge, reach_rows

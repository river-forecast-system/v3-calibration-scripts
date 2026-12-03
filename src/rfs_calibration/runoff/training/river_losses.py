"""
Losing rivers as a loss in the routing, not in the runoff. Optional, river by river: only the gauges listed as enabled
can have a loss, and every other river routes as before. A losing gauge's river gives up

    L(t) = min(p(t) Q(t), cap),    p(t) = sigmoid(a + b cos(2 pi doy / 365.25) + c sin(2 pi doy / 365.25))

of the flow Q(t) reaching it: a share of the flow that varies through the year, up to a cap so that peaks lose no more
than the cap. With p below 1 the flow left, Q - L, is never negative, and every river downstream receives that flow
routed on. The losing gauges are a static list (scale.losses, marked from the gauges alone) and their p and cap are
fitted to the gauges before the runoff model is trained: the natural flow at the gauge is what the gauges upstream
observed, routed down, plus ERA5's runoff of the cells between; the loss is what the gauge did not see.

In training, the loss enters where the gauges are compared: an area whose gauge loses compares its gauge's flow less L
with the observation, and every gauge downstream receives L routed from the losing river as less flow. The runoff
model is unchanged, its output still the runoff. In production, river-route takes the same L from the losing river's
outflow at every routing step.
"""

import numpy as np
import pandas as pd
import scipy.fft
import scipy.optimize

from rfs_calibration.runoff.routing import point_responses, route_exact

from rfs_calibration.runoff.training.basin import HOUR
from rfs_calibration.runoff.config import DAYS

YEAR = 2 * np.pi * DAYS.dayofyear.to_numpy() / 365.25
HARMONICS = np.stack([np.ones(len(DAYS)), np.cos(YEAR), np.sin(YEAR)], axis=1)  # (days, 3)


def fraction(coef: np.ndarray) -> np.ndarray:
    """(days,) the share of the flow lost on each day."""
    return 1 / (1 + np.exp(-HARMONICS @ coef))


def loss(q: np.ndarray, p: np.ndarray, cap: float) -> np.ndarray:
    """The flow a losing river gives up: p of it, at most cap (m³/s)."""
    return np.minimum(p * np.maximum(q, 0), cap)


def route_series(h: np.ndarray, series: np.ndarray, n_fft: int) -> np.ndarray:
    """(gauges, days) the flow series (m³/s) taken at a river, as it arrives at the gauges of responses h."""
    spectrum = scipy.fft.rfft(series * 86400, n=n_fft)  # m³ a day on one m²: a depth of that many m
    return scipy.fft.irfft(scipy.fft.rfft(h, n=n_fft, axis=1) * spectrum[None, :], n=n_fft, axis=1)[:, :len(DAYS)]


def apply_losses(flows: np.ndarray, inputs, table: pd.DataFrame, points: dict, n_fft: int) -> np.ndarray:
    """(gauges, days) the flows at every gauge with the losses taken, from their flows without them: the losing rivers
    upstream first, each taking its loss from the flow that reaches it and passing the rest on."""
    flows = flows.copy()
    lrow = inputs.gauges['lrow'].to_numpy()
    for r in sorted(table['lrow'].unique()):
        spec = table[table['lrow'] == r].iloc[0]
        at = np.flatnonzero(lrow == r)
        lost = loss(flows[at[0]], fraction(spec[['a', 'b', 'c']].to_numpy(dtype=float)), float(spec['cap']))
        if r in points:
            below, h = points[r]
            flows[below] -= route_series(h, lost, n_fft)
        flows[at] -= lost[None, :]
    return flows


def fit_reach(natural: np.ndarray, observed: np.ndarray, days: np.ndarray) -> dict:
    """p's coefficients and the cap that best turn the natural flow into the observed one over the given days, on
    weekly means (the timing within a week is the routing's, not the loss's), as relative squared error."""
    weeks = days[: (days.size // 7) * 7].reshape(-1, 7)
    nat, obs = natural[weeks].mean(axis=1), observed[weeks].mean(axis=1)
    harm = HARMONICS[weeks].mean(axis=1)
    scale = max(obs.mean(), 1e-6)

    def error(x):
        p = 1 / (1 + np.exp(-harm @ x[:3]))
        sim = nat - np.minimum(p * nat, np.exp(x[3]))
        return np.mean(((sim - obs) / scale) ** 2)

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
    lost = np.minimum(p * nat, np.exp(log_cap))
    return {'a': a, 'b': b, 'c': c, 'cap': float(np.exp(log_cap)), 'error': float(best.fun),
            'error_none': float(np.mean(((nat - obs) / scale) ** 2)), 'lost_m3s': float(lost.mean()),
            'natural_m3s': float(nat.mean()), 'observed_m3s': float(obs.mean())}


def static_list() -> set[int]:
    """The losing gauges, fixed before any training: the marked gauges (scale.losses), and every gauge whose reach
    loses at least a tenth of what the gauges above it observed whatever the runoff between them (lost_min), over at
    least a year."""
    from rfs_calibration.runoff.config import WORK

    reaches = pd.read_parquet(WORK / 'losses' / 'reaches.parquet')
    marked = set(pd.read_parquet(WORK / 'losses' / 'marked_losing.parquet')['gid'].astype(int))
    return marked | set(reaches.loc[(reaches['lost_min_frac'] >= 0.1) & (reaches['days'] >= 365), 'gid'].astype(int))


def fit_basin_losses(inputs, responses, enabled: set[int], train_all: bool = False) -> pd.DataFrame:
    """Each losing gauge's p and cap, among the gauges enabled (a loss is optional, turned on river by river), fitted on the training days to its observed flow from the natural flow reaching
    it: the gauges directly upstream, observed and routed down, plus ERA5's runoff of the cells between. A gauge is
    kept only with a gauge upstream, two years observed with them, runoff between them under half the flow, and a loss
    that lowers the weekly error by a fifth and is at least 2% of the flow."""
    from rfs_calibration.runoff.training.basin import routed_cells
    from rfs_calibration.runoff.config import WORK, period_masks

    cells_of, h_of, _ = responses
    gauges = inputs.gauges
    lrow = gauges['lrow'].to_numpy()
    gid_index = {int(g): i for i, g in enumerate(gauges['gid'])}
    reaches = pd.read_parquet(WORK / 'losses' / 'reaches.parquet').set_index('gid')
    losing = static_list() & enabled
    candidates = [i for i, g in enumerate(gauges['gid']) if int(g) in losing and gauges['fitted'].iloc[i]
                  and int(g) in reaches.index]
    if not candidates:
        return pd.DataFrame(columns=['gid', 'lrow', 'kept'])
    ups = {i: [gid_index[int(u)] for u in reaches.loc[int(gauges['gid'].iloc[i]), 'up_gids'] if int(u) in gid_index]
           for i in candidates}
    n_lags = next(x.shape[1] for x in h_of if x.size)
    n_fft = scipy.fft.next_fast_len(len(DAYS) + n_lags)
    points = point_responses(inputs, sorted({int(lrow[u]) for i in candidates for u in ups[i]}), n_lags)
    masks = period_masks()
    era5_spectra = None
    rows = []
    for i in candidates:
        record = {'gid': int(gauges['gid'].iloc[i]), 'lrow': int(lrow[i]), 'station': gauges['station_name'].iloc[i],
                  'km2': float(gauges['model_km2'].iloc[i]), 'up_rows': [int(lrow[u]) for u in ups[i]]}
        if not ups[i]:
            rows.append({**record, 'kept': False, 'why': 'no gauge upstream'})
            continue
        natural = np.zeros(len(DAYS))
        valid = np.isfinite(inputs.observed[i])
        for u in ups[i]:
            below, h = points[int(lrow[u])]
            k = np.flatnonzero(below == i)
            valid &= np.isfinite(inputs.observed[u])
            natural += route_series(h[k], np.nan_to_num(inputs.observed[u]), n_fft)[0]
        local = ~np.isin(cells_of[i], np.unique(np.concatenate([cells_of[u] for u in ups[i]])))
        if era5_spectra is None:
            era5_spectra = scipy.fft.rfft(inputs.depth, n=n_fft, axis=1)
        between = routed_cells(h_of[i][local], era5_spectra, cells_of[i][local], n_fft, len(DAYS))
        natural += between
        fit_days = (DAYS.year.to_numpy() >= 1951) if train_all else masks['train']  # every year for the production model
        days = np.flatnonzero(valid & fit_days)
        record.update(days=int(days.size),
                      between_share=float(between[days].mean() / max(natural[days].mean(), 1e-9)) if days.size else np.nan)
        if days.size < 730:
            rows.append({**record, 'kept': False, 'why': 'under two years with every gauge observed'})
            continue
        if record['between_share'] > 0.5:  # the loss would mostly measure ERA5's error between the gauges
            rows.append({**record, 'kept': False, 'why': 'runoff between the gauges over half the flow'})
            continue
        fit = fit_reach(natural, inputs.observed[i], days)
        test_days = np.flatnonzero(valid & masks['test'])
        if test_days.size >= 365:  # the same curve on the held-out years, unseen by the fit
            p = fraction(np.array([fit['a'], fit['b'], fit['c']]))
            w = test_days[: (test_days.size // 7) * 7].reshape(-1, 7)
            nat, obs = natural[w].mean(axis=1), inputs.observed[i][w].mean(axis=1)
            sim = nat - np.minimum(p[w].mean(axis=1) * nat, fit['cap'])
            s = max(obs.mean(), 1e-6)
            fit['test_error'] = float(np.mean(((sim - obs) / s) ** 2))
            fit['test_error_none'] = float(np.mean(((nat - obs) / s) ** 2))
        kept = fit['error'] < 0.8 * fit['error_none'] and fit['lost_m3s'] > 0.02 * fit['natural_m3s']
        rows.append({**record, **fit, 'kept': kept, 'why': '' if kept else 'the loss explains too little'})
    return pd.DataFrame(rows)


def losses_of(table: pd.DataFrame, inputs) -> tuple[dict, dict, dict]:
    """The kept losing gauges' losses, spread along their reaches. Each gauge's reach is the main stem from the gauges
    directly upstream of it down to its own river; every river of it gives up a share of the loss by its share w of
    the reach's travel time (Muskingum K), 1 - (1 - p)^w of its flow and at most w cap, so that the shares compound to
    p of the flow through the whole reach and add up to at most cap. Returns {river row: (p (days,), cap, w, coefficients)} for the
    routing (with the coefficients (a, b, c) of p, from which river-route computes it), {gauge row: (p, cap)} for training (the reach's loss taken at its gauge), and {gauge row: [river rows]}."""
    k = inputs.network['muskingumK'].to_numpy(dtype=float)
    per_river, per_gauge, reaches = {}, {}, {}
    for _, r in table[table['kept'] == True].drop_duplicates('lrow').iterrows():
        coefficients = np.array([r['a'], r['b'], r['c']], dtype=float)
        g, p = int(r['lrow']), fraction(coefficients).astype(np.float32)
        rivers = {g}
        for u in r['up_rows']:
            x = int(inputs.next_local[int(u)])
            path = []
            while 0 <= x < g:
                path.append(x)
                x = int(inputs.next_local[x])
            if x == g:  # the path from the gauge above reaches this gauge
                rivers.update(path)
        rivers = sorted(rivers)
        w = k[rivers] / k[rivers].sum() if k[rivers].sum() > 0 else np.full(len(rivers), 1 / len(rivers))
        for river, share in zip(rivers, w):
            per_river[river] = (p, float(r['cap']), float(share), coefficients)
        per_gauge[g] = (p, float(r['cap']))
        reaches[g] = rivers
    return per_river, per_gauge, reaches

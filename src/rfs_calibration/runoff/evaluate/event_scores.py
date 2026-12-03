"""
Event scores of simulated discharge against the gauges, part of every trial's evaluation. Every day at every gauge is an
event or not: flow above the 90th, 95th or 99th percentile, the percentile taken over the training days, and flow above
the 2-, 5-, 10-, 25- and 50-year flood (rp2 ... rp50), from a Gumbel fit by moments of the annual maxima of the training
years (gauges with at least 10 complete years). Two kinds of threshold for the simulation:

    obs   the observed percentile: is the magnitude right (a bias shows as too many or too few events)
    own   the simulation's own percentile over the same days: does it find the events, as a flood system that sets its
          warning levels on its own model climate does

Per gauge, runoff (era5, corrected), period (train, test), event and tolerance: hits a, false alarms b, misses c, correct
negatives d. Tolerance 0 counts the same day; tolerance 1 a day either side: an observed event is a hit when the
simulation has an event the day before, of or after it (else a miss), and a simulated event is a false alarm when the
observations have none within a day of it. Pooled over gauges they give POD, FAR, CSI, F1, frequency bias, ETS, HSS and PSS (scores()).

basin.write_outputs writes each basin's counts (events.parquet) and run_trial.merge the trial's; for a trial run
before that, --backfill computes them from its series.npz.

    python -m rfs_calibration.runoff.evaluate.event_scores --backfill T57_river-losses
    python -m rfs_calibration.runoff.evaluate.event_scores --trial smoke_t60_event-f1 --reference T57_river-losses
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from rfs_calibration.runoff.config import DAYS, GLOBAL, TRIALS, period_masks

QUANTILES = {'q90': 0.9, 'q95': 0.95, 'q99': 0.99}
RETURN_PERIODS = (2, 5, 10, 25, 50)  # years: events above the flood of each, from a Gumbel fit of annual maxima
MIN_YEARS = 10  # complete training years of annual maxima a return-period flood is fitted from
PERIODS = ('train', 'test')


def gumbel_floods(series: np.ndarray, years: np.ndarray, train: np.ndarray, valid: np.ndarray) -> dict | None:
    """{'rpT': the T-year flood} from the annual maxima of the training years with at least 300 valid days, by a
    Gumbel distribution fitted by moments; None with fewer than MIN_YEARS such years."""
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


def gauge_counts(gid: int, observed: np.ndarray, flows: dict) -> list[dict]:
    """The contingency counts of one gauge: observed (days,), flows {runoff: (days,)} on the same days."""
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
        if obs_rp:  # the simulation's own floods, from its annual maxima over the same days
            own_q.update(gumbel_floods(sim, years, train, valid) or {})
        for period in PERIODS:
            mask = masks[period] & valid
            if mask.sum() < 365:
                continue
            for e in [k for k in obs_q if k in own_q]:
                eo = mask & (np.where(valid, observed, -np.inf) > obs_q[e])  # every day; events only in the period
                for kind, t in (('obs', obs_q[e]), ('own', own_q[e])):
                    es = mask & (sim > t)
                    base = {'gid': int(gid), 'runoff': runoff, 'period': period, 'event': e, 'threshold': kind}
                    a, b, c = (es & eo).sum(), (es & ~eo).sum(), (~es & eo).sum()
                    rows.append({**base, 'tolerance': 0, 'a': int(a), 'b': int(b), 'c': int(c),
                                 'd': int(mask.sum() - a - b - c)})
                    # within a day: an observed event found by a simulated one the day before, of, or after it
                    near_s, near_o = within_a_day(es), within_a_day(eo)
                    a1, c1, b1 = (eo & near_s).sum(), (eo & ~near_s).sum(), (es & ~near_o).sum()
                    rows.append({**base, 'tolerance': 1, 'a': int(a1), 'b': int(b1), 'c': int(c1),
                                 'd': int(max(mask.sum() - a1 - b1 - c1, 0))})
    return rows


def within_a_day(e: np.ndarray) -> np.ndarray:
    """(days,) whether a day or either of its neighbours is an event."""
    out = e.copy()
    out[1:] |= e[:-1]
    out[:-1] |= e[1:]
    return out


def scores(t: pd.DataFrame) -> pd.DataFrame:
    """The scores of contingency counts (columns a, b, c, d), row by row."""
    a, b, c, d = (t[k].astype(float) for k in 'abcd')
    n = a + b + c + d
    ar = (a + b) * (a + c) / n
    expected = ((a + b) * (a + c) + (c + d) * (b + d)) / n
    with np.errstate(divide='ignore', invalid='ignore'):
        return t.assign(POD=a / (a + c), FAR=b / (a + b), CSI=a / (a + b + c), F1=2 * a / (2 * a + b + c),
                        bias=(a + b) / (a + c), ETS=(a - ar) / (a + b + c - ar),
                        HSS=(a + d - expected) / (n - expected), PSS=a / (a + c) - b / (b + d))


def pooled(events: pd.DataFrame, gauges=None) -> pd.DataFrame:
    """The counts summed over the gauges (all, or those given) and scored, per runoff, period, event and threshold."""
    if gauges is not None:
        events = events[events['gid'].isin(gauges)]
    if 'tolerance' not in events:  # counted before the tolerance was added: the same day only
        events = events.assign(tolerance=0)
    keys = ['runoff', 'period', 'event', 'threshold', 'tolerance']
    return scores(events.groupby(keys, as_index=False)[['a', 'b', 'c', 'd']].sum())


def per_gauge(events: pd.DataFrame) -> pd.DataFrame:
    """Each gauge's own scores."""
    return scores(events)


def _basin_from_series(path) -> pd.DataFrame:
    gauges = pd.read_parquet(GLOBAL / 'gauges.parquet')
    row = dict(zip(gauges['gid'].astype(int), range(len(gauges))))
    observed = np.load(GLOBAL / 'observed.npy', mmap_mode='r')
    s = np.load(path)
    rows = []
    for g, gid in enumerate(s['gid']):
        rows += gauge_counts(int(gid), np.asarray(observed[row[int(gid)]], dtype=np.float64),
                             {'era5': s['era5'][g], 'corrected': s['corrected'][g]})
    return pd.DataFrame(rows)


def backfill(trial: str, jobs: int = 24) -> pd.DataFrame:
    """A trial's event counts from its series.npz, written as the trial's events.parquet."""
    paths = sorted((TRIALS / trial / 'basins').glob('*/series.npz'))
    with ProcessPoolExecutor(jobs) as pool:
        events = pd.concat(pool.map(_basin_from_series, paths, chunksize=20), ignore_index=True)
    events.to_parquet(TRIALS / trial / 'events.parquet')
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--backfill', nargs='*', default=[], help='trials to compute from their series.npz')
    parser.add_argument('--trial', help='a trial to compare with --reference on the same gauges')
    parser.add_argument('--reference', default='T57_river-losses')
    parser.add_argument('--jobs', type=int, default=24)
    args = parser.parse_args()
    for trial in args.backfill:
        e = backfill(trial, args.jobs)
        print(f'{trial}: {e["gid"].nunique():,} gauges')
    if args.trial:
        new = pd.read_parquet(TRIALS / args.trial / 'events.parquet')
        ref = pd.read_parquet(TRIALS / args.reference / 'events.parquet')
        common = set(new['gid']) & set(ref['gid'])
        pd.set_option('display.width', 220)
        rows = []
        for name, e in ((args.reference, ref), (args.trial, new)):
            p = pooled(e, common)
            rows.append(p[(p['period'] == 'test')].assign(trial=name))  # both tolerances
        t = pd.concat(rows)
        t = t[(t['runoff'] == 'corrected') | (t['trial'] == args.reference)]
        print(f'{len(common):,} gauges, held-out years')
        print(t[['trial', 'runoff', 'event', 'threshold', 'tolerance', 'a', 'b', 'c', 'POD', 'FAR', 'CSI', 'F1', 'bias',
                 'ETS']].round(3).sort_values(['tolerance', 'event', 'threshold', 'trial', 'runoff']).to_string(index=False))
        # the usual ranking on the same gauges: held-out KGE below -1, below -0.41, 10th percentile, median
        k = {}
        for trial in (args.reference, args.trial):
            sc = pd.read_parquet(TRIALS / trial / 'scores.parquet')
            sc = sc[(sc['runoff'] == 'corrected') & (sc['period'] == 'test') & sc['gid'].isin(common)]
            k[trial] = sc.drop_duplicates('gid').set_index('gid')['kge']
        both = k[args.reference].index.intersection(k[args.trial].index)
        for trial, v in k.items():
            v = v.loc[both]
            print(f'{trial}: {len(v)} gauges, KGE below -1 {(v < -1).sum()}, below -0.41 {(v < -0.41).sum()}, '
                  f'p10 {v.quantile(0.1):.3f}, median {v.median():.3f}')


if __name__ == '__main__':
    main()

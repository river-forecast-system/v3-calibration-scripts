"""
How much water reaches lose between nested gauges, from the gauges themselves, with no model. Written to
work/losses/reaches.parquet.

A reach runs from one or more fitted gauges (U) to the next fitted gauge downstream (D). Over the training days all of
them observed (at least 365), its observed gain is D's mean flow less the U's. A negative gain means the reach loses
water whatever the runoff between the gauges: lost_min is that much, the least it loses. The runoff between the gauges is
estimated from ERA5's training-mean runoff of the cells draining to D and not to a U (era5_between), as it is
(lost_era5) and scaled by the U's observed over ERA5 flow (lost_scaled), the reach's own ERA5 bias:

    lost = observed U + runoff between - observed D, at least 0

Days over 1 m³/s per km² are dropped as fill values. Flows in m³/s; a gauge's ERA5 flow is the training mean of the depths of every cell over every river upstream of it.

Then the losing gauges, the static list training.river_losses may give a loss to, are written beside it:

    losses/marked_losing.parquet    gid, obs_up, obs_down: the gauges whose observed flow is less than what the fitted
                                    gauges directly above them observe
    losses/enabled.parquet          gid: the marked gauges, and every gauge whose reach loses at least a tenth of what
                                    the gauges above it observed over at least a year (lost_min_frac >= 0.1), the list
                                    the trial's --river-losses enables

The prototype marked 2,491 of the 2,662 reaches it had with less flow downstream; which 171 it left out and why is not
recorded, so every one of them is marked here.

Each file is written once; a file that exists is kept, so delete it to compute it again.

    python 3_runoff_calibration/2_river_losses.py
"""

import argparse
import bisect
import logging

import numpy as np
import pandas as pd

from rfs_calibration.runoff.config import GLOBAL, WORK, period_masks, read_network

logger = logging.getLogger('losses')
OUT = WORK / 'losses'


def river_flows(train: np.ndarray) -> np.ndarray:
    """(rivers,) each river's ERA5 training-mean inflow in m³/s: its cells' mean depth (m a day) times its area of
    each cell (m²), over 86,400 s."""
    era5 = np.load(GLOBAL / 'era5_daily.npy', mmap_mode='r')
    days = np.flatnonzero(train)
    mean = np.zeros(era5.shape[0])
    for i in range(0, era5.shape[0], 4096):  # cells in blocks, so the memory stays small
        mean[i:i + 4096] = np.asarray(era5[i:i + 4096][:, days], dtype=np.float64).mean(axis=1)
    w = np.load(GLOBAL / 'river_weights.npz')
    river = np.repeat(np.arange(w['indptr'].size - 1), np.diff(w['indptr']))
    return np.bincount(river, weights=w['weight'] * mean[w['cell']], minlength=w['indptr'].size - 1) / 86400


def immediate_upstream(rows: np.ndarray, lo: np.ndarray) -> list[list[int]]:
    """For each gauge (sorted by row), the gauges directly upstream of it: inside its range of rows and not inside
    another such gauge's range (in DFS order a river's upstream rivers are the rows lo..row)."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--min-days', type=int, default=365)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'reaches.parquet').exists():
        write_reaches(args)
    write_lists(pd.read_parquet(OUT / 'reaches.parquet'))


def write_lists(reaches: pd.DataFrame) -> None:
    """The marked losing gauges and the enabled list, each unless it exists."""
    if not (OUT / 'marked_losing.parquet').exists():
        marked = reaches.loc[reaches['obs_down'] < reaches['obs_up'], ['gid', 'obs_up', 'obs_down']]
        marked.reset_index(drop=True).to_parquet(OUT / 'marked_losing.parquet')
        logger.info(f'{len(marked)} gauges marked losing')
    if not (OUT / 'enabled.parquet').exists():
        from rfs_calibration.runoff.training.river_losses import static_list

        enabled = pd.DataFrame({'gid': sorted(static_list())})
        enabled.to_parquet(OUT / 'enabled.parquet')
        logger.info(f'{len(enabled)} gauges enabled to lose water')


def write_reaches(args: argparse.Namespace) -> None:
    """Every reach between nested fitted gauges and what it loses, to losses/reaches.parquet."""
    train = period_masks()['train']
    upstream_count = read_network()['upstreamCount'].to_numpy()
    flows = river_flows(train)
    cumulative = np.concatenate([[0.0], np.cumsum(flows)])
    logger.info('ERA5 river flows done')

    gauges = pd.read_parquet(GLOBAL / 'gauges.parquet')
    observed = np.load(GLOBAL / 'observed.npy', mmap_mode='r')
    fitted = gauges[gauges.fitted].reset_index().rename(columns={'index': 'obs_row'}).sort_values('row', kind='stable')
    rows = fitted['row'].to_numpy()
    lo = rows - upstream_count[rows]
    era5 = cumulative[rows + 1] - cumulative[lo]
    ups = immediate_upstream(rows, lo)
    days = np.flatnonzero(train)
    out = []
    for i, up in enumerate(ups):
        if not up:
            continue
        d = fitted.iloc[i]
        obs_d = np.asarray(observed[d.obs_row, days], dtype=np.float64)
        obs_u = np.asarray(observed[fitted['obs_row'].to_numpy()[up]][:, days], dtype=np.float64)
        # a day over 1 m³/s per km² (31,500 mm a year) is a fill value or a unit error, not flow, as in basin_inputs
        obs_d[obs_d > d.model_km2] = np.nan
        obs_u[obs_u > fitted['model_km2'].to_numpy()[up][:, None]] = np.nan
        common = np.isfinite(obs_d) & np.isfinite(obs_u).all(axis=0)
        if common.sum() < args.min_days:
            continue
        q_d, q_u = obs_d[common].mean(), obs_u[:, common].sum(axis=0).mean()
        e_u = era5[up].sum()
        between = era5[i] - e_u
        scaled = between * (q_u / e_u) if e_u > 0 else np.nan
        out.append({'gid': int(d.gid), 'basin_row': int(d.row), 'up_gids': fitted['gid'].to_numpy()[up].tolist(),
                    'n_up': len(up), 'days': int(common.sum()), 'km2': float(d.model_km2),
                    'km2_up': float(fitted['model_km2'].to_numpy()[up].sum()),
                    'obs_down': q_d, 'obs_up': q_u, 'era5_down': float(era5[i]), 'era5_up': float(e_u),
                    'era5_between': float(between), 'obs_gain': q_d - q_u,
                    'lost_min': max(0.0, q_u - q_d), 'lost_era5': max(0.0, q_u + between - q_d),
                    'lost_scaled': max(0.0, q_u + scaled - q_d) if np.isfinite(scaled) else np.nan})
    reaches = pd.DataFrame(out)
    for col in ('lost_min', 'lost_era5', 'lost_scaled'):
        reaches[col + '_frac'] = reaches[col] / (reaches.obs_up + reaches.era5_between.clip(lower=0))
    partial = OUT / 'reaches.partial.parquet'
    reaches.to_parquet(partial)
    partial.rename(OUT / 'reaches.parquet')
    losing = reaches.obs_gain < 0
    logger.info(f'{len(reaches)} reaches with {args.min_days}+ common days; {int(losing.sum())} '
                f'({losing.mean():.0%}) carry less water at the downstream gauge than at the upstream ones')


if __name__ == '__main__':
    main()

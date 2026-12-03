"""
Prepare the global inputs of the scaled runoff bias correction, each stage cached in work/global/ and skipped when its
output exists:

    gauges       gauges.parquet: from the DuckDB gauge database, assigned, non-duplicate, non-CARAVAN gauges on rivers of the network whose river's
                 area from the ERA5 weights is within --max-area-error of the provider's
    weights      river_weights.npz and cells.parquet: every river's weights (m² of each ERA5 cell) in network order
    observed     observed.npy (gauges, days) daily mean discharge from the gauge database, NaN without data, and the
                 gauges' fitted / scored flags from their days in each period
    era5         era5_daily.npy (cells, days) daily ERA5 runoff depth, the sum of each UTC day's hours, NaN read as 0
    basins       basins.parquet: the outermost watersheds of the fitted gauges, each a run of network rows in DFS order

    python -m rfs_calibration.runoff.training.prepare --jobs 28
"""

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import zarr

from rfs_calibration.runoff.config import DAYS, ERA5, GAUGE_DB, GLOBAL, GRID_STEP, WEIGHTS, period_masks, read_network

logger = logging.getLogger('prepare')


# --------------------------------------------------------------------------------------------------------- weights
def stage_weights() -> None:
    if (GLOBAL / 'river_weights.npz').exists():
        return
    network = read_network()
    weights = pd.read_parquet(WEIGHTS, columns=['river_id', 'x_index', 'y_index', 'area_sqm'])
    weights = weights.rename(columns={'river_id': 'riverId'})
    weights['row'] = pd.Index(network['riverId']).get_indexer(weights['riverId'])
    weights = weights[weights['row'] >= 0].sort_values(['row', 'y_index', 'x_index'], kind='stable')
    cells = weights[['x_index', 'y_index']].drop_duplicates().sort_values(['y_index', 'x_index']).reset_index(drop=True)
    cells['lon'] = (cells['x_index'] * GRID_STEP + 180) % 360 - 180
    cells['lat'] = 90 - cells['y_index'] * GRID_STEP
    key = pd.MultiIndex.from_frame(cells[['x_index', 'y_index']])
    cell = key.get_indexer(pd.MultiIndex.from_frame(weights[['x_index', 'y_index']]))
    indptr = np.zeros(network.shape[0] + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(weights['row'], minlength=network.shape[0]))
    cells.to_parquet(GLOBAL / 'cells.parquet')
    np.savez(GLOBAL / 'river_weights.npz', indptr=indptr, cell=cell.astype(np.int32),
             weight=weights['area_sqm'].to_numpy(np.float32))
    logger.info(f'weights: {weights.shape[0]} weights of {cells.shape[0]} cells')


def upstream_area_km2(network: pd.DataFrame) -> np.ndarray:
    """Each river's upstream area from the ERA5 weights: the sum over the run of rows of its watershed."""
    w = np.load(GLOBAL / 'river_weights.npz')
    own = np.add.reduceat(np.append(w['weight'].astype(np.float64), 0), w['indptr'][:-1]) * (np.diff(w['indptr']) > 0)
    cumulative = np.concatenate([[0], np.cumsum(own)])
    rows = np.arange(network.shape[0])
    return (cumulative[rows + 1] - cumulative[rows - network['upstreamCount'].to_numpy()]) / 1e6


# ---------------------------------------------------------------------------------------------------------- gauges
def stage_gauges(max_area_error: float) -> None:
    if (GLOBAL / 'gauges_candidates.parquet').exists():
        return
    network = read_network()
    connection = duckdb.connect(str(GAUGE_DB), read_only=True)
    locations = connection.sql(
        """
        select l.gid, l.final_river_id as riverId, p.provider, l.gauge_id, l.station_name, l.river_name,
            l.latitude, l.longitude, l.provider_area_km2, l.duplicate_of_gid, l.first_time, l.last_time
        from locations l join providers p using (provider_id)
        where l.river_status = 'assigned' and l.n_discharge > 0
        """
    ).df()
    connection.close()
    n0 = locations.shape[0]
    locations = locations[locations['duplicate_of_gid'].isna() & ~locations['provider'].str.contains('CARAVAN')]
    locations['row'] = pd.Index(network['riverId']).get_indexer(locations['riverId'])
    locations = locations[locations['row'] >= 0].copy()
    locations['model_km2'] = upstream_area_km2(network)[locations['row']]
    error = (locations['model_km2'] / locations['provider_area_km2'] - 1).abs()
    locations = locations[(error <= max_area_error) | locations['provider_area_km2'].isna()]
    first, stop = int(DAYS[0].timestamp()), int((DAYS[-1] + pd.Timedelta(days=1)).timestamp())
    locations = locations[(locations['last_time'] >= first) & (locations['first_time'] < stop)]
    locations = locations.sort_values('row').reset_index(drop=True)
    locations.drop(columns='duplicate_of_gid').to_parquet(GLOBAL / 'gauges_candidates.parquet')
    logger.info(f'gauges: {locations.shape[0]} candidates of {n0} assigned')


def stage_observed() -> None:
    if (GLOBAL / 'gauges.parquet').exists():
        return
    gauges = pd.read_parquet(GLOBAL / 'gauges_candidates.parquet')
    first = int(DAYS[0].timestamp())
    stop = int((DAYS[-1] + pd.Timedelta(days=1)).timestamp())
    observed = np.full((gauges.shape[0], len(DAYS)), np.nan, dtype=np.float32)
    position = pd.Series(np.arange(gauges.shape[0]), index=gauges['gid'].to_numpy())
    connection = duckdb.connect(str(GAUGE_DB), read_only=True)
    started = time.perf_counter()
    for block in np.array_split(gauges['gid'].to_numpy(), max(1, gauges.shape[0] // 2000)):
        wanted = pd.DataFrame({'gid': block})
        connection.register('wanted', wanted)
        rows = connection.sql(
            f"""
            select m.gid, cast((m.time - {first}) // 86400 as integer) as day, avg(m.discharge) as q
            from measurements m join wanted w using (gid)
            where m.time >= {first} and m.time < {stop} and m.discharge is not null
            group by m.gid, day
            """
        ).fetchnumpy()
        observed[position[rows['gid']].to_numpy(), rows['day']] = rows['q']
        connection.unregister('wanted')
    connection.close()
    observed[~np.isfinite(observed) | (observed < 0)] = np.nan
    logger.info(f'observed: {observed.shape} read in {time.perf_counter() - started:.0f} s')
    masks = period_masks()
    for name, mask in masks.items():
        gauges[f'days_{name}'] = np.isfinite(observed[:, mask]).sum(axis=1)
    with np.errstate(invalid='ignore'):
        mean_train = np.nanmean(np.where(masks['train'], observed, np.nan), axis=1)
    gauges['fitted'] = (gauges['days_train'] >= 730) & (mean_train > 0)
    gauges['scored'] = gauges['fitted'] | (gauges['days_test'] >= 365)
    keep = gauges['scored'].to_numpy()
    np.save(GLOBAL / 'observed.npy', observed[keep])
    gauges[keep].reset_index(drop=True).to_parquet(GLOBAL / 'gauges.parquet')
    logger.info(f'gauges: {int(gauges["fitted"].sum())} fitted, {int(keep.sum())} scored, '
                f'{int((gauges["days_test"] >= 365).sum())} with a year in the held-out blocks')


# ------------------------------------------------------------------------------------------------------------- ERA5
def extract_year(year: int, x_index: np.ndarray, y_index: np.ndarray, out_path: str, n_cells: int) -> str:
    """Daily sums of one year of hourly ERA5 at every cell, written into the year's columns of the memmap."""
    started = time.perf_counter()
    group = zarr.open_group(str(ERA5 / f'{year}.zarr'), mode='r')
    ro = group['ro']
    # a store that starts after 00 UTC of 1 January (ERA5-Land's first, 1950-01-01 01:00) has its first day's
    # missing hours read as no runoff
    unit, origin = group['valid_time'].attrs['units'].split(' since ')
    lead = int((pd.Timestamp(origin) + pd.Timedelta(int(group['valid_time'][0]), unit=unit[0])
                - pd.Timestamp(f'{year}-01-01')) / pd.Timedelta(hours=1))
    n_hours = lead + ro.shape[0]
    first_day = (pd.Timestamp(f'{year}-01-01') - DAYS[0]).days
    n_days = n_hours // 24
    out = np.lib.format.open_memmap(out_path, mode='r+')
    tiles = pd.DataFrame({'ty': y_index // 16, 'tx': x_index // 16, 'i': np.arange(n_cells)})
    for (ty, tx), group in tiles.groupby(['ty', 'tx']):
        tile = ro[:, ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16]
        tile = np.nan_to_num(tile, nan=0.0)
        if lead:
            tile = np.concatenate([np.zeros((lead, *tile.shape[1:]), dtype=tile.dtype), tile])
        daily = tile.reshape(n_days, 24, *tile.shape[1:]).sum(axis=1, dtype=np.float64)
        values = daily[:, y_index[group['i']] - ty * 16, x_index[group['i']] - tx * 16]  # (days, cells)
        out[group['i'].to_numpy(), first_day:first_day + n_days] = values.T.astype(np.float32)
    out.flush()
    return f'{year}: {n_days} days in {time.perf_counter() - started:.0f} s'


def stage_era5(jobs: int) -> None:
    path = GLOBAL / 'era5_daily.npy'
    if path.exists() and (GLOBAL / 'era5_daily.done').exists():
        return
    cells = pd.read_parquet(GLOBAL / 'cells.parquet')
    out = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(cells.shape[0], len(DAYS)))
    del out
    years = list(range(DAYS[0].year, DAYS[-1].year + 1))
    x, y = cells['x_index'].to_numpy(), cells['y_index'].to_numpy()
    with ProcessPoolExecutor(jobs) as pool:
        for message in pool.map(extract_year, years, [x] * len(years), [y] * len(years), [str(path)] * len(years),
                                [cells.shape[0]] * len(years)):
            logger.info(f'era5 {message}')
    (GLOBAL / 'era5_daily.done').touch()


# ----------------------------------------------------------------------------------------------------------- basins
def stage_basins() -> None:
    if (GLOBAL / 'basins.parquet').exists():
        return
    network = read_network()
    gauges = pd.read_parquet(GLOBAL / 'gauges.parquet')
    upstream = network['upstreamCount'].to_numpy()
    rows = np.unique(gauges.loc[gauges['fitted'], 'row'].to_numpy())
    starts = rows - upstream[rows]
    # outermost runs: a run is inside another when it starts at or after that one's start and ends before its end
    order = np.lexsort((-rows, starts))
    outer, end = [], -1
    for i in order:
        if rows[i] > end:
            outer.append(i)
            end = rows[i]
    area = upstream_area_km2(network)
    w = np.load(GLOBAL / 'river_weights.npz')
    records = []
    for i in outer:
        start, outlet = starts[i], rows[i]
        cells = np.unique(w['cell'][w['indptr'][start]:w['indptr'][outlet + 1]])
        inside = (gauges['row'] >= start) & (gauges['row'] <= outlet)
        records.append({
            'basin': int(network['riverId'].iloc[outlet]), 'start': int(start), 'outlet': int(outlet),
            'n_rivers': int(outlet - start + 1), 'n_cells': int(cells.shape[0]), 'area_km2': float(area[outlet]),
            'n_fitted': int((inside & gauges['fitted']).sum()), 'n_scored': int(inside.sum()),
        })
    basins = pd.DataFrame(records).sort_values('n_cells', ascending=False).reset_index(drop=True)
    basins.to_parquet(GLOBAL / 'basins.parquet')
    logger.info(f'basins: {basins.shape[0]} holding {basins.n_fitted.sum()} fitted gauges, '
                f'{basins.n_cells.sum()} basin-cells; largest {basins.n_cells.max()} cells')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', type=int, default=28)
    parser.add_argument('--max-area-error', type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    GLOBAL.mkdir(parents=True, exist_ok=True)
    stage_weights()
    stage_gauges(args.max_area_error)
    stage_observed()
    stage_era5(args.jobs)
    stage_basins()


if __name__ == '__main__':
    main()

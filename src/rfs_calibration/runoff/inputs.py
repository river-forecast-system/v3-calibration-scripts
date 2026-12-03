"""
The inputs of the runoff correction, prepared once per work folder into paths.inputs; each file is skipped when it
exists:

    river_weights.npz   every river's weights (m² of each grid cell) in network order: indptr, cell, weight
    cells.parquet       the grid cells the weights read: x_index, y_index, lon, lat
    gauges.parquet      the gauges trained on or scored: assigned, not duplicates, not CARAVAN, on a river of the
                        network whose upstream area from the weights is within half of the provider's
    observed.npy        (gauges, days) daily mean discharge, m³/s, NaN without data
    era5_daily.npy      (cells, days) daily runoff depth, m, the sum of each UTC day's hours, of whichever forcing
    basins.parquet      the outermost watersheds of the fitted gauges, each a run of network rows in DFS order

A gauge is fitted with at least two years of training days and a positive mean, and scored when fitted or with a year
in the held-out blocks.
"""

import logging
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
import pandas as pd
import zarr

from rfs_calibration.runoff.config import DAYS, GRID_STEPS, Paths, period_masks

logger = logging.getLogger(__name__)
MAX_AREA_ERROR = 0.5  # a gauge's upstream area from the weights within this share of the provider's
RUNOFF = 'era5_daily.npy'  # named for ERA5, the first forcing, so existing work folders are read as they are


def prepare(paths: Paths, jobs: int) -> None:
    """Every input, each unless it exists."""
    paths.inputs.mkdir(parents=True, exist_ok=True)
    network = pd.read_parquet(paths.network)
    weights(paths, network)
    gauges(paths, network)
    observed(paths)
    runoff(paths, jobs)
    basins(paths, network)


def weights(paths: Paths, network: pd.DataFrame) -> None:
    if (paths.inputs / 'river_weights.npz').exists():
        return
    table = pd.read_parquet(paths.weights, columns=['river_id', 'x_index', 'y_index', 'area_sqm'])
    table['row'] = pd.Index(network['riverId']).get_indexer(table['river_id'])
    table = table[table['row'] >= 0].sort_values(['row', 'y_index', 'x_index'], kind='stable')
    cells = table[['x_index', 'y_index']].drop_duplicates().sort_values(['y_index', 'x_index']).reset_index(drop=True)
    step = GRID_STEPS[paths.grid]
    cells['lon'] = (cells['x_index'] * step + 180) % 360 - 180
    cells['lat'] = 90 - cells['y_index'] * step
    key = pd.MultiIndex.from_frame(cells[['x_index', 'y_index']])
    cell = key.get_indexer(pd.MultiIndex.from_frame(table[['x_index', 'y_index']]))
    indptr = np.zeros(network.shape[0] + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(table['row'], minlength=network.shape[0]))
    cells.to_parquet(paths.inputs / 'cells.parquet')
    np.savez(paths.inputs / 'river_weights.npz', indptr=indptr, cell=cell.astype(np.int32),
             weight=table['area_sqm'].to_numpy(np.float32))
    logger.info(f'weights: {table.shape[0]} weights of {cells.shape[0]} cells')


def upstream_area_km2(paths: Paths, network: pd.DataFrame) -> np.ndarray:
    """Each river's upstream area from the weights: the sum over the run of rows of its watershed."""
    w = np.load(paths.inputs / 'river_weights.npz')
    own = np.add.reduceat(np.append(w['weight'].astype(np.float64), 0), w['indptr'][:-1]) * (np.diff(w['indptr']) > 0)
    cumulative = np.concatenate([[0], np.cumsum(own)])
    rows = np.arange(network.shape[0])
    return (cumulative[rows + 1] - cumulative[rows - network['upstreamCount'].to_numpy()]) / 1e6


def gauges(paths: Paths, network: pd.DataFrame) -> None:
    if (paths.inputs / 'gauges_candidates.parquet').exists():
        return
    connection = duckdb.connect(str(paths.gauge_db), read_only=True)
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
    locations['model_km2'] = upstream_area_km2(paths, network)[locations['row']]
    error = (locations['model_km2'] / locations['provider_area_km2'] - 1).abs()
    locations = locations[(error <= MAX_AREA_ERROR) | locations['provider_area_km2'].isna()]
    first, stop = int(DAYS[0].timestamp()), int((DAYS[-1] + pd.Timedelta(days=1)).timestamp())
    locations = locations[(locations['last_time'] >= first) & (locations['first_time'] < stop)]
    locations = locations.sort_values('row').reset_index(drop=True)
    locations.drop(columns='duplicate_of_gid').to_parquet(paths.inputs / 'gauges_candidates.parquet')
    logger.info(f'gauges: {locations.shape[0]} candidates of {n0} assigned')


def observed(paths: Paths) -> None:
    if (paths.inputs / 'gauges.parquet').exists():
        return
    table = pd.read_parquet(paths.inputs / 'gauges_candidates.parquet')
    first, stop = int(DAYS[0].timestamp()), int((DAYS[-1] + pd.Timedelta(days=1)).timestamp())
    flows = np.full((table.shape[0], len(DAYS)), np.nan, dtype=np.float32)
    position = pd.Series(np.arange(table.shape[0]), index=table['gid'].to_numpy())
    connection = duckdb.connect(str(paths.gauge_db), read_only=True)
    for block in np.array_split(table['gid'].to_numpy(), max(1, table.shape[0] // 2000)):
        connection.register('wanted', pd.DataFrame({'gid': block}))
        rows = connection.sql(
            f"""
            select m.gid, cast((m.time - {first}) // 86400 as integer) as day, avg(m.discharge) as q
            from measurements m join wanted w using (gid)
            where m.time >= {first} and m.time < {stop} and m.discharge is not null
            group by m.gid, day
            """
        ).fetchnumpy()
        flows[position[rows['gid']].to_numpy(), rows['day']] = rows['q']
        connection.unregister('wanted')
    connection.close()
    flows[~np.isfinite(flows) | (flows < 0)] = np.nan
    masks = period_masks()
    for name, mask in masks.items():
        table[f'days_{name}'] = np.isfinite(flows[:, mask]).sum(axis=1)
    with np.errstate(invalid='ignore'):
        mean_train = np.nanmean(np.where(masks['train'], flows, np.nan), axis=1)
    table['fitted'] = (table['days_train'] >= 730) & (mean_train > 0)
    table['scored'] = table['fitted'] | (table['days_test'] >= 365)
    keep = table['scored'].to_numpy()
    np.save(paths.inputs / 'observed.npy', flows[keep])
    table[keep].reset_index(drop=True).to_parquet(paths.inputs / 'gauges.parquet')
    logger.info(f'gauges: {int(table["fitted"].sum())} fitted, {int(keep.sum())} scored')


def runoff_year(forcings: str, year: int, x_index: np.ndarray, y_index: np.ndarray, out_path: str) -> str:
    """One year's daily sums of the hourly runoff at every cell, written into its columns of the memmap."""
    group = zarr.open_group(f'{forcings}/{year}.zarr', mode='r')
    ro = group['ro']
    # a store that starts after 00 UTC of 1 January (ERA5-Land's first, 1950-01-01 01:00) has its first day's missing
    # hours read as no runoff
    unit, origin = group['valid_time'].attrs['units'].split(' since ')
    lead = int((pd.Timestamp(origin) + pd.Timedelta(int(group['valid_time'][0]), unit=unit[0])
                - pd.Timestamp(f'{year}-01-01')) / pd.Timedelta(hours=1))
    n_days = (lead + ro.shape[0]) // 24
    first_day = (pd.Timestamp(f'{year}-01-01') - DAYS[0]).days
    out = np.lib.format.open_memmap(out_path, mode='r+')
    tiles = pd.DataFrame({'ty': y_index // 16, 'tx': x_index // 16, 'i': np.arange(x_index.size)})
    for (ty, tx), cells in tiles.groupby(['ty', 'tx']):
        tile = np.nan_to_num(ro[:, ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16], nan=0.0)
        if lead:
            tile = np.concatenate([np.zeros((lead, *tile.shape[1:]), dtype=tile.dtype), tile])
        daily = tile.reshape(n_days, 24, *tile.shape[1:]).sum(axis=1, dtype=np.float64)
        values = daily[:, y_index[cells['i']] - ty * 16, x_index[cells['i']] - tx * 16]
        out[cells['i'].to_numpy(), first_day:first_day + n_days] = values.T.astype(np.float32)
    out.flush()
    return f'{year}: {n_days} days'


def runoff(paths: Paths, jobs: int) -> None:
    path, done = paths.inputs / RUNOFF, paths.inputs / 'era5_daily.done'
    if done.exists():
        return
    cells = pd.read_parquet(paths.inputs / 'cells.parquet')
    np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(cells.shape[0], len(DAYS)))
    years = list(range(DAYS[0].year, DAYS[-1].year + 1))
    x, y = cells['x_index'].to_numpy(), cells['y_index'].to_numpy()
    with ProcessPoolExecutor(jobs) as pool:
        for message in pool.map(runoff_year, [str(paths.forcings)] * len(years), years, [x] * len(years),
                                [y] * len(years), [str(path)] * len(years)):
            logger.info(f'runoff {message}')
    done.touch()


def basins(paths: Paths, network: pd.DataFrame) -> None:
    if (paths.inputs / 'basins.parquet').exists():
        return
    table = pd.read_parquet(paths.inputs / 'gauges.parquet')
    upstream = network['upstreamCount'].to_numpy()
    rows = np.unique(table.loc[table['fitted'], 'row'].to_numpy())
    starts = rows - upstream[rows]
    # outermost runs: a run is inside another when it starts at or after that one's start and ends before its end
    outer, end = [], -1
    for i in np.lexsort((-rows, starts)):
        if rows[i] > end:
            outer.append(i)
            end = rows[i]
    area = upstream_area_km2(paths, network)
    w = np.load(paths.inputs / 'river_weights.npz')
    records = []
    for i in outer:
        start, outlet = starts[i], rows[i]
        inside = (table['row'] >= start) & (table['row'] <= outlet)
        records.append({
            'basin': int(network['riverId'].iloc[outlet]), 'start': int(start), 'outlet': int(outlet),
            'n_rivers': int(outlet - start + 1),
            'n_cells': int(np.unique(w['cell'][w['indptr'][start]:w['indptr'][outlet + 1]]).shape[0]),
            'area_km2': float(area[outlet]), 'n_fitted': int((inside & table['fitted']).sum()),
            'n_scored': int(inside.sum()),
        })
    table = pd.DataFrame(records).sort_values('n_cells', ascending=False).reset_index(drop=True)
    table.to_parquet(paths.inputs / 'basins.parquet')
    logger.info(f'basins: {table.shape[0]} holding {table.n_fitted.sum()} fitted gauges')

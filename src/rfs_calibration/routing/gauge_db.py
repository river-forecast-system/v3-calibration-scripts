"""
Reading gauges from a river gauge database, SQLite (.sqlite) or DuckDB (.duckdb), into river-route's Observations.

The database has a locations table, a row per gauge with its gid, provider_id, gauge_id, the final_river_id it was
assigned to, its river_status, and the first_time and last_time of its measurements, a providers table naming each
provider_id, and a measurements table of discharge by gid and time, in unix seconds UTC. query and daily_means read
either format, chosen by the file's extension, so a caller never opens the database itself.

Moved from river_route.calibration.gauges in river-route 4, which keeps the class, renamed Observations, and no
database reader. A copy of rfs-lsm's rfs_lsm/data/gauge_db.py, so these scripts do not depend on rfs-lsm.
"""

import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from river_route.calibration import Observations

__all__ = ['daily_means', 'query', 'read_gauges']

type PathInput = str | Path
type IntArray = np.ndarray

LOCATIONS_SQL = """
    select l.gid, l.final_river_id as riverId, p.provider, l.gauge_id
    from locations l join providers p using (provider_id)
    where l.river_status = 'assigned' and l.n_discharge > 0 and l.first_time < ? and l.last_time >= ?
    order by l.gid
"""
GIDS_PER_QUERY = 2000  # a DuckDB query reads this many gauges, named in the query so its block statistics skip the rest


def is_duckdb(database: PathInput) -> bool:
    return Path(database).suffix == '.duckdb'


def query(database: PathInput, sql: str, params: tuple = ()) -> pd.DataFrame:
    """The rows of a query on a gauge database, opened read only; ? marks the parameters in either database."""
    database = Path(database).expanduser()
    if is_duckdb(database):
        with duckdb.connect(str(database), read_only=True) as connection:
            return connection.execute(sql, list(params)).df()
    connection = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    try:
        return pd.read_sql(sql, connection, params=params)
    finally:
        connection.close()


def daily_means(database: PathInput, gids: IntArray, days: pd.DatetimeIndex) -> np.ndarray:
    """
    (days, gids) the mean of each UTC day's discharge at each gauge, NaN without data. The database averages each day,
    so a gauge's every measurement never passes through Python.
    """
    database = Path(database).expanduser()
    gids = np.asarray(gids, dtype=np.int64)
    first, stop = int(days[0].timestamp()), int((days[-1] + pd.Timedelta(days=1)).timestamp())
    observed = np.full((days.shape[0], gids.shape[0]), np.nan)
    column_of = {int(gid): column for column, gid in enumerate(gids)}
    if is_duckdb(database):
        with duckdb.connect(str(database), read_only=True) as connection:
            for block in np.array_split(gids, max(1, -(-gids.shape[0] // GIDS_PER_QUERY))):
                if block.size == 0:
                    continue
                # the gids and times are written into the query: a bound parameter keeps DuckDB from skipping blocks
                rows = connection.execute(
                    f'select gid, (time - {first}) // 86400 as day, avg(discharge) as mean from measurements '
                    f'where gid in ({", ".join(map(str, block.tolist()))}) and time >= {first} and time < {stop} '
                    'and discharge is not null group by gid, day'
                ).fetchnumpy()
                columns = np.array([column_of[int(gid)] for gid in rows['gid']], dtype=np.int64)
                observed[rows['day'].astype(np.int64), columns] = rows['mean']
        return observed
    connection = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    try:
        for column, gid in enumerate(gids):
            rows = connection.execute(
                'select (time - ?) / 86400 as day, avg(discharge) from measurements '
                'where gid = ? and time >= ? and time < ? and discharge is not null group by day',
                (first, int(gid), first, stop),
            ).fetchall()
            if rows:
                day, mean = np.array(rows, dtype=np.float64).T
                observed[day.astype(np.int64), column] = mean
    finally:
        connection.close()
    return observed


def read_gauges(database: PathInput, river_ids: IntArray, start: str, end: str, *, min_days: int = 365) -> Observations:
    """
    Read the gauges on the given rivers with discharge from a river gauge database, with their daily mean discharge
    from start up to end.

    Args:
        database: path to the database, which is opened read only
        river_ids: the riverIds of the rivers routed; gauges on any other river are skipped
        start: the first day read, such as '2000-01-01'
        end: the day after the last day read
        min_days: the fewest days with an observation a gauge must have to be kept

    Returns:
        Observations: the gauges kept, in gid order
    """
    days = pd.date_range(start, end, freq='D', inclusive='left')
    first, stop = int(days[0].timestamp()), int((days[-1] + pd.Timedelta(days=1)).timestamp())
    locations = query(database, LOCATIONS_SQL, (stop, first))
    locations = locations[locations['riverId'].isin(np.asarray(river_ids))].reset_index(drop=True)
    observed = daily_means(database, locations['gid'].to_numpy(), days)
    kept = np.count_nonzero(np.isfinite(observed), axis=0) >= min_days
    locations = locations[kept].reset_index(drop=True)
    return Observations(locations, pd.DataFrame(observed[:, kept], index=days, columns=locations['gid'].to_numpy()))

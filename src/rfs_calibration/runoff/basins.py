"""
One basin's inputs, and its areas: the units the correction is trained in.

A basin is the watershed of a fitted gauge with no fitted gauge downstream, a run of network rows in DFS order. Each
fitted gauge's area is the rivers draining to it and to no fitted gauge upstream of it. Each grid cell is corrected by
the model of the area holding the most of its volume (the weights of its rivers), or, with blend S > 0, where an area
holds the most of no cell, by the mix of the models of the areas holding at least S of it (plan_areas).

With split cells, each grid cell is cut into one piece per area its rivers drain to, and per whether those rivers are
on a main stem between gauges, each piece a cell of its own with the grid cell's depth: every area then corrects its
own pieces only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rfs_calibration.runoff.config import period_masks


@dataclass
class BasinInputs:
    """The arrays of one basin, local rows 0..rivers-1 in DFS order and local cells 0..cells-1."""

    basin: int
    network: pd.DataFrame  # the rows of the basin, its outlet's nextRiverId -1
    next_local: np.ndarray  # (rivers,) local row of each river's downstream river, -1 at the outlet
    upstream: np.ndarray  # (rivers,) upstreamCount
    indptr: np.ndarray  # (rivers + 1,) each river's first weight
    cell: np.ndarray  # (weights,) local cell
    weight: np.ndarray  # (weights,) m² of the cell in the river's catchment
    cells: np.ndarray  # (cells,) global cell
    depth: np.ndarray  # (cells, days) daily runoff depth, m
    gauges: pd.DataFrame  # the gauges inside, with local row 'lrow' and 'fitted'
    observed: np.ndarray  # (gauges, days)


def area_of_rivers(upstream: np.ndarray, area_rows: np.ndarray, n_rivers: int) -> np.ndarray:
    """(rivers,) the area of each river: the smallest gauged watershed holding it, -1 outside every one."""
    river_area = np.full(n_rivers, -1)
    for a in np.argsort(upstream[area_rows])[::-1]:
        river_area[area_rows[a] - upstream[area_rows[a]]:area_rows[a] + 1] = a
    return river_area


def load_basin(record: dict, network: pd.DataFrame, weights: dict, runoff: np.ndarray, gauges: pd.DataFrame,
               observed: np.ndarray, split_cells: bool) -> BasinInputs:
    """The inputs of the basin of a basins.parquet record, from the global inputs."""
    start, outlet = int(record['start']), int(record['outlet'])
    rows = network.iloc[start:outlet + 1].copy()
    rows.loc[rows.index[-1], 'nextRiverId'] = -1
    next_local = pd.Index(rows['riverId']).get_indexer(rows['nextRiverId'])
    indptr = weights['indptr'][start:outlet + 2] - weights['indptr'][start]
    cells, local_cell = np.unique(weights['cell'][weights['indptr'][start]:weights['indptr'][outlet + 1]],
                                  return_inverse=True)
    inside = ((gauges['row'] >= start) & (gauges['row'] <= outlet)).to_numpy()
    basin_gauges = gauges[inside].copy()
    basin_gauges['lrow'] = basin_gauges['row'] - start
    observed_here = np.asarray(observed[np.flatnonzero(inside)], dtype=np.float32)
    # a gauge whose training record is flat (a fill value), whose mean is impossible for its area (over 1 m³/s per
    # km², 31,500 mm a year), or that has under two years of training days cannot be fitted
    with np.errstate(invalid='ignore', divide='ignore'):
        train_obs = observed_here[:, period_masks()['train']]
        flat = ~(np.nanstd(train_obs, axis=1) > 0)
        impossible = np.nanmean(train_obs, axis=1) / basin_gauges['model_km2'].to_numpy() > 1.0
    short = np.isfinite(train_obs).sum(axis=1) < 730
    basin_gauges['fitted'] = basin_gauges['fitted'].to_numpy() & ~flat & ~impossible & ~short
    depth = np.asarray(runoff[cells], dtype=np.float32)
    if split_cells:
        up = rows['upstreamCount'].to_numpy()
        area_rows = np.unique(basin_gauges.loc[basin_gauges['fitted'], 'lrow'].to_numpy())
        river_area = area_of_rivers(up, area_rows, rows.shape[0])
        # the main stems: the rivers from each fitted gauge down to the next fitted gauge, where a reach loses what it
        # loses; their pieces are kept apart from the tributaries'
        on_stem = np.zeros(rows.shape[0], dtype=bool)
        is_area_row = np.zeros(rows.shape[0], dtype=bool)
        is_area_row[area_rows] = True
        for r in area_rows:
            x = next_local[r]
            while x >= 0 and not is_area_row[x]:
                on_stem[x] = True
                x = next_local[x]
            if x >= 0:
                on_stem[x] = True
        river_of_weight = np.repeat(np.arange(rows.shape[0]), np.diff(indptr))
        n_keys = 2 * (area_rows.size + 1)
        key = local_cell.astype(np.int64) * n_keys + 2 * (river_area[river_of_weight] + 1) + on_stem[river_of_weight]
        pieces, local_cell = np.unique(key, return_inverse=True)
        cells, depth = cells[pieces // n_keys], depth[pieces // n_keys]
    return BasinInputs(
        basin=int(record['basin']), network=rows.reset_index(drop=True), next_local=next_local,
        upstream=rows['upstreamCount'].to_numpy(), indptr=indptr, cell=local_cell.astype(np.int64),
        weight=weights['weight'][weights['indptr'][start]:weights['indptr'][outlet + 1]].astype(np.float32),
        cells=cells, depth=depth, gauges=basin_gauges.reset_index(drop=True), observed=observed_here,
    )


def plan_areas(inputs: BasinInputs, blend: float = 0.0) -> dict:
    """
    The areas of a basin:

        cell_owner   (cells,) the area holding the most of each cell, whose model corrects it
        gauge_area   (gauges,) each fitted gauge's area, -1 for gauges not fitted
        area_rows    (areas,) each area's gauged river
        order        the areas that correct a cell, in river order
        blend        with blend S > 0: (cell, area, share) rows, each cell's areas and their shares. An area holding
                     the most of no cell would be corrected only by other areas' models, so each cell of which such an
                     area holds at least S mixes the models of every area holding at least S of it, by share summing
                     to 1; every other cell holds one row, its owner's, of share 1
    """
    gauges = inputs.gauges
    fitted = gauges['fitted'].to_numpy()
    n_cells = inputs.cells.shape[0]
    area_rows = np.unique(gauges.loc[fitted, 'lrow'].to_numpy())
    if area_rows.size == 0:  # no gauge here can be fitted: the basin stays uncorrected, and is only scored
        return {'cell_owner': np.full(n_cells, -1), 'gauge_area': np.full(gauges.shape[0], -1), 'order': [],
                'area_rows': area_rows}
    n_rivers = inputs.next_local.shape[0]
    river_area = area_of_rivers(inputs.upstream, area_rows, n_rivers)
    volume = np.zeros((n_cells, area_rows.shape[0]))
    np.add.at(volume, (inputs.cell, river_area[np.repeat(np.arange(n_rivers), np.diff(inputs.indptr))]), inputs.weight)
    cell_owner = np.argmax(volume, axis=1)
    gauge_area = np.full(gauges.shape[0], -1)
    gauge_area[fitted] = np.searchsorted(area_rows, gauges.loc[fitted, 'lrow'].to_numpy())
    plan = {'cell_owner': cell_owner, 'gauge_area': gauge_area, 'area_rows': area_rows,
            'order': [a for a in np.argsort(area_rows) if np.any(cell_owner == a)]}
    if blend > 0:
        share = volume / np.maximum(volume.sum(axis=1, keepdims=True), 1e-9)
        without_cells = np.setdiff1d(np.arange(area_rows.shape[0]), cell_owner)
        keep = (share >= blend) & (share[:, without_cells] >= blend).any(axis=1, keepdims=True)
        keep[np.arange(n_cells), cell_owner] = True
        share = np.where(keep, share, 0.0)
        share /= np.maximum(share.sum(axis=1, keepdims=True), 1e-12)
        c, a = np.nonzero(share)
        plan['blend'] = (c, a, share[c, a].astype(np.float32))
        plan['order'] = [x for x in np.argsort(area_rows) if np.any(a == x)]
    return plan


def model_rows(plan: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every cell's (cell, area, share) rows: its owner's alone, or with blend its mix."""
    if 'blend' in plan:
        return plan['blend']
    n_cells = plan['cell_owner'].shape[0]
    return np.arange(n_cells), plan['cell_owner'], np.ones(n_cells, dtype=np.float32)

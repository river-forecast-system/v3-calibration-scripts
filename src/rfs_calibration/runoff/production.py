"""
The trained correction as production uses it, and the corrected forcings.

    export(paths, trial)            trials/<trial>/runoff_correction.pt, the model, and river_losses.parquet, the losing
                                    rivers production routing must apply for the corrected runoff to give the flows it
                                    was trained to
    RunoffCorrection.load(path)     the model, on the CPU: correct_daily and correct_hourly
    correct_forcings(...)           each year's <year>.zarr corrected, in the layout river-route reads unchanged

The model is one table of area networks (w1, b1, w2, b2) and, for every grid cell it corrects, its mean depth mu, its
grid position, and its (area, share) rows: one row of share 1, or with blend the areas whose outputs it mixes. Its
inputs and correction are those of training (features.py, model.py).
"""

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

from rfs_calibration.runoff.config import Paths
from rfs_calibration.runoff.features import HISTORY_DAYS, runoff_features, time_features
from rfs_calibration.runoff.model import to_depth


class RunoffCorrection(torch.nn.Module):
    def __init__(self, w1, b1, w2, b2, pair_cell, pair_area, pair_share, mu, x_index, y_index, metadata: dict):
        super().__init__()
        for name, value in (('w1', w1), ('b1', b1), ('w2', w2), ('b2', b2), ('pair_share', pair_share), ('mu', mu)):
            self.register_buffer(name, torch.tensor(np.array(value, dtype=np.float32)))
        for name, value in (('pair_cell', pair_cell), ('pair_area', pair_area), ('x_index', x_index),
                            ('y_index', y_index)):
            self.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.int64))
        self.metadata = metadata

    def save(self, path: Path) -> None:
        torch.save({'state': self.state_dict(), 'metadata': self.metadata}, path)

    @classmethod
    def load(cls, path: Path) -> RunoffCorrection:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        s = saved['state']
        return cls(s['w1'], s['b1'], s['w2'], s['b2'], s['pair_cell'], s['pair_area'], s['pair_share'], s['mu'],
                   s['x_index'], s['y_index'], saved['metadata']).eval()

    def subset(self, index) -> RunoffCorrection:
        """The model of the cells at index (positions in this model's cell order), sharing the area table."""
        index = torch.as_tensor(np.asarray(index), dtype=torch.int64)
        position = torch.full((self.mu.shape[0],), -1, dtype=torch.int64)
        position[index] = torch.arange(index.shape[0])
        new_cell = position[self.pair_cell]
        kept = torch.nonzero(new_cell >= 0).ravel()
        kept = kept[torch.argsort(new_cell[kept], stable=True)]
        return RunoffCorrection(self.w1, self.b1, self.w2, self.b2, new_cell[kept], self.pair_area[kept],
                                self.pair_share[kept], self.mu[index], self.x_index[index], self.y_index[index],
                                self.metadata).eval()

    @torch.no_grad()
    def correct_daily(self, depth: np.ndarray, days: pd.DatetimeIndex, cells_per_batch: int = 4096) -> np.ndarray:
        """(cells, days) corrected daily depths of (cells, days) daily depths at the model's cells, in order. The first
        HISTORY_DAYS days only feed the lags and means of the days after them."""
        options = self.metadata['options']
        depth = np.asarray(depth, dtype=np.float32)
        toy = torch.tensor(time_features(days))
        out = np.empty_like(depth)
        bounds = torch.searchsorted(self.pair_cell, torch.arange(0, depth.shape[0] + cells_per_batch, cells_per_batch))
        for i, start in enumerate(range(0, depth.shape[0], cells_per_batch)):
            part = slice(start, start + cells_per_batch)
            rows = slice(int(bounds[i]), int(bounds[i + 1]))
            cell, area = self.pair_cell[rows] - start, self.pair_area[rows]
            d, mu = torch.tensor(depth[part]), self.mu[part]
            x = torch.cat([torch.tensor(runoff_features(depth[part], mu.numpy())),
                           toy.expand(d.shape[0], -1, -1)], dim=2)[cell]
            h = torch.tanh(torch.einsum('ctf,cfh->cth', x, self.w1[area]) + self.b1[area][:, None, :])
            o = torch.einsum('cth,cho->cto', h, self.w2[area]) + self.b2[area][:, None, :]
            mixed = torch.zeros(d.shape + (2,)).index_add_(0, cell, self.pair_share[rows][:, None, None] * o)
            out[part] = to_depth(d, mu, mixed, options['bound'], options['floor'], options['base_cap']).numpy()
        return out

    def correct_hourly(self, depth: np.ndarray, hours: pd.DatetimeIndex) -> np.ndarray:
        """(cells, hours) corrected hourly depths of whole UTC days: each day's hours scaled by the day's corrected
        over raw depth, so each day keeps its corrected mass and its hourly shape; a day of no raw runoff that is given
        some spreads it evenly over its hours."""
        depth = np.asarray(depth, dtype=np.float32)
        n_cells, n_hours = depth.shape
        by_day = depth.reshape(n_cells, -1, 24)
        daily = by_day.sum(axis=2, dtype=np.float64)
        corrected = self.correct_daily(daily, pd.DatetimeIndex(hours[::24]).normalize()).astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(daily > 0, corrected / daily, 0.0)
        spread = np.where(daily > 0, 0.0, corrected / 24)
        return (by_day * ratio[..., None] + spread[..., None]).reshape(n_cells, n_hours).astype(np.float32)


# --------------------------------------------------------------------------------------------------------- export
def export(paths: Paths, trial: str) -> None:
    """trials/<trial>/runoff_correction.pt and river_losses.parquet, each written once."""
    trial_dir = paths.trial(trial)
    model_path, losses_path = trial_dir / 'runoff_correction.pt', trial_dir / 'river_losses.parquet'
    if not model_path.exists():
        model = from_trial(trial_dir, pd.read_parquet(paths.inputs / 'cells.parquet'), paths.grid)
        model.save(model_path)
    if not losses_path.exists():
        export_river_losses(trial_dir).to_parquet(losses_path, index=False)


def from_trial(trial_dir: Path, cells_table: pd.DataFrame, grid: str) -> RunoffCorrection:
    """The model of a trial's correction.npz, its repeated area networks collapsed to distinct rows. A cell any of
    whose networks did not train to finite weights is left out, and so left uncorrected."""
    saved = np.load(trial_dir / 'correction.npz')
    n_rows = saved['pair_cell'].shape[0]
    flat = np.concatenate([saved['w1'].reshape(n_rows, -1), saved['b1'], saved['w2'].reshape(n_rows, -1),
                           saved['b2']], 1)
    bad = np.zeros(saved['cells'].shape[0], dtype=bool)
    bad[saved['pair_cell'][~np.isfinite(flat).all(axis=1)]] = True
    keep = ~bad & np.isfinite(saved['mu'])
    kept = keep[saved['pair_cell']]
    pair_cell = (np.cumsum(keep) - 1)[saved['pair_cell'][kept]]
    table, pair_area = np.unique(np.ascontiguousarray(flat[kept]), axis=0, return_inverse=True)
    n_in, hidden = saved['w1'].shape[1], saved['w1'].shape[2]
    w1, b1, w2, b2 = np.split(table, np.cumsum([n_in * hidden, hidden, hidden * 2]), axis=1)
    cells = cells_table.iloc[saved['cells'][keep]]
    metadata = {'trial': trial_dir.name, 'options': json.loads((trial_dir / 'options.json').read_text()),
                'grid': grid, 'n_cells': int(keep.sum()), 'n_cells_left_out': int((~keep).sum()),
                'n_cells_mixed': int((np.bincount(pair_cell, minlength=int(keep.sum())) > 1).sum()),
                'n_areas': int(table.shape[0])}
    return RunoffCorrection(w1.reshape(-1, n_in, hidden), b1, w2.reshape(-1, hidden, 2), b2, pair_cell,
                            pair_area.ravel(), saved['pair_share'][kept], saved['mu'][keep],
                            cells['x_index'].to_numpy(), cells['y_index'].to_numpy(), metadata).eval()


def export_river_losses(trial_dir: Path) -> pd.DataFrame:
    """
    Every losing river of the trial: riverId, gaugeRiverId (its reach's gauged river), a, b, c, cap (m³/s), share.
    River r gives up 1 - (1 - p(t))^share of the flow leaving it, at most share * cap, with
    p(t) = sigmoid(a + b cos(2π doy / 365.25) + c sin(2π doy / 365.25)).
    """
    tables = [pd.read_parquet(p) for p in sorted((trial_dir / 'basins').glob('*/river_losses.parquet'))]
    if not tables:
        return pd.DataFrame(columns=['riverId', 'gaugeRiverId', 'a', 'b', 'c', 'cap', 'share'])
    return pd.concat(tables, ignore_index=True).sort_values('riverId', ignore_index=True)


# ------------------------------------------------------------------------------------------------ the forcings
def correct_year(model_path: str, year: int, source_dir: str, out_dir: str) -> str:
    """<out_dir>/<year>.zarr, the corrected copy of <source_dir>/<year>.zarr, unless it exists. The lags read the last
    HISTORY_DAYS days of the year before; the earliest year's own last days stand in for them."""
    torch.set_num_threads(1)
    source, target = Path(source_dir) / f'{year}.zarr', Path(out_dir) / f'{year}.zarr'
    if target.exists():
        return f'{year}: exists'
    partial = target.with_suffix('.partial.zarr')
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(source, partial)
    model = RunoffCorrection.load(Path(model_path))
    x, y = model.x_index.numpy(), model.y_index.numpy()
    group = zarr.open_group(str(source), mode='r')
    raw = group['ro']
    # a store that starts after 00 UTC (ERA5 at 07:00 on 1940-01-01): its first hours are zeros while correcting, so
    # the model sees whole days, and are dropped again when writing
    unit, origin = group['valid_time'].attrs['units'].split(' since ')
    step = {'hours': 'h', 'seconds': 's'}[unit]
    first_hour = pd.Timestamp(origin) + pd.Timedelta(int(group['valid_time'][0]), unit=step)
    lead = int((first_hour - pd.Timestamp(f'{year}-01-01')) / pd.Timedelta(hours=1))
    before_path = Path(source_dir) / f'{year - 1}.zarr'
    if before_path.exists():
        before = zarr.open_group(str(before_path), mode='r')['ro']
    elif any(p.stem.isdigit() and int(p.stem) < year for p in Path(source_dir).glob('*.zarr')):
        raise FileNotFoundError(f'{before_path} is missing but an earlier year exists: a gap in the forcings')
    else:
        before = raw
    out = zarr.open_group(str(partial), mode='r+')['ro']
    n_history = HISTORY_DAYS * 24
    hours = pd.date_range(pd.Timestamp(f'{year}-01-01') - pd.Timedelta(hours=n_history),
                          periods=n_history + lead + raw.shape[0], freq='h')
    tiles = pd.DataFrame({'ty': y // 16, 'tx': x // 16, 'i': np.arange(x.shape[0])})
    for (ty, tx), cells in tiles.groupby(['ty', 'tx']):
        window = (slice(None), slice(ty * 16, (ty + 1) * 16), slice(tx * 16, (tx + 1) * 16))
        tile = raw[window]
        i = cells['i'].to_numpy()
        yy, xx = y[i] - ty * 16, x[i] - tx * 16
        history = before[-n_history:, ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16][:, yy, xx].T
        series = np.concatenate([np.nan_to_num(history, nan=0.0), np.zeros((i.size, lead), dtype=tile.dtype),
                                 np.nan_to_num(tile[:, yy, xx].T, nan=0.0)], axis=1)
        tile[:, yy, xx] = model.subset(i).correct_hourly(series, hours)[:, n_history + lead:].T
        out[window] = tile
    partial.rename(target)
    return f'{year}: {x.shape[0]:,} cells'


def correct_forcings(model_path: Path, source_dir: Path, out_dir: Path, first: int, last: int, jobs: int) -> None:
    """Every year from first to last corrected, jobs years at once, one CPU core each."""
    out_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(first, last + 1))
    n = len(years)
    with ProcessPoolExecutor(jobs) as pool:
        for message in pool.map(correct_year, [str(model_path)] * n, years, [str(source_dir)] * n, [str(out_dir)] * n):
            print(message, flush=True)

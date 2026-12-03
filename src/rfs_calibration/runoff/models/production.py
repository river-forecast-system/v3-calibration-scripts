"""
The production form of a trained runoff correction: one PyTorch module holding every area's model as a batched table,
run on the CPU ahead of river-route. Ported from the prototype's scale/production.py.

    model = RunoffCorrection.load('runoff_correction.pt')                 # CPU
    daily = model.correct_daily(depth_daily, days)                          # (cells, days) m/day
    hourly = model.correct_hourly(depth_hourly, hours)                      # (cells, hours), whole UTC days

The features and the correction are those of rfs_calibration.runoff.features and of training: log1p of the cell's depth over mu at lags
0..7 days and its trailing means over 14, 30, and 90 days, sin and cos of the day of year, and one-hot month, through a
16-unit tanh MLP to d' = d exp(m) + mu softplus(b). A cell corrected by one area's model holds one (area, share 1)
pair; a cell trained with --blend holds the areas whose outputs it mixes, by share, before the bounds, as in training.

Write it from a trained trial, and correct ERA5 with it (models.apply_production), which writes corrected stores to disk
that river-route routes as ordinary forcing files:

    python 3_runoff_calibration/4_export.py --trial <trial>     # trials/<trial>/runoff_correction.pt, river_losses.parquet
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rfs_calibration.runoff.config import GRID, GRID_STEP

LAGS = (0, 1, 2, 3, 4, 5, 6, 7)
MEANS = (14, 30, 90)


class RunoffCorrection(torch.nn.Module):
    def __init__(self, w1, b1, w2, b2, pair_cell, pair_area, pair_share, mu, x_index, y_index, metadata=None):
        """w1, b1, w2, b2: the table of area models; pair_cell, pair_area, pair_share: each cell's areas and their
        shares, in cell order; mu, x_index, y_index: each cell's mean depth and ERA5 grid position."""
        super().__init__()
        for name, value in (('w1', w1), ('b1', b1), ('w2', w2), ('b2', b2), ('pair_share', pair_share), ('mu', mu)):
            self.register_buffer(name, torch.tensor(np.array(value, dtype=np.float32)))
        for name, value in (('pair_cell', pair_cell), ('pair_area', pair_area), ('x_index', x_index),
                            ('y_index', y_index)):
            self.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.int64))
        self.metadata = metadata or {}

    # ------------------------------------------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        torch.save({'state': self.state_dict(), 'metadata': self.metadata}, path)

    @classmethod
    def load(cls, path: str | Path) -> 'RunoffCorrection':
        saved = torch.load(path, map_location='cpu', weights_only=True)
        state = saved['state']
        if 'cell_area' in state:  # a model written before blending: one area per cell
            n = state['cell_area'].shape[0]
            state['pair_cell'], state['pair_area'], state['pair_share'] = torch.arange(n), state['cell_area'], torch.ones(n)
        return cls(state['w1'], state['b1'], state['w2'], state['b2'], state['pair_cell'], state['pair_area'],
                   state['pair_share'], state['mu'], state['x_index'], state['y_index'], saved['metadata']).eval()

    def subset(self, index) -> 'RunoffCorrection':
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

    # ---------------------------------------------------------------------------------------------------- features
    @staticmethod
    def _lagged(x: torch.Tensor, lag: int) -> torch.Tensor:
        """(cells, days) x lag days before, the first day repeated before the series begins."""
        return x if lag == 0 else torch.cat([x[:, :1].expand(-1, lag), x[:, :-lag]], dim=1)

    @staticmethod
    def _trailing_mean(x: torch.Tensor, window: int) -> torch.Tensor:
        padded = torch.cat([x[:, :1].expand(-1, window), x], dim=1)
        cumulative = torch.cumsum(padded.double(), dim=1)
        return ((cumulative[:, window:] - cumulative[:, :-window]) / window).float()

    def features(self, depth: torch.Tensor, days: pd.DatetimeIndex, mu: torch.Tensor) -> torch.Tensor:
        """(cells, days, 25) the model's inputs for (cells, days) daily depths, in meters, of cells of mean mu."""
        scaled = depth / mu[:, None]
        runoff = [self._lagged(scaled, k) for k in LAGS] + [self._trailing_mean(scaled, w) for w in MEANS]
        runoff = torch.log1p(torch.clamp(torch.stack(runoff, dim=2), min=-0.99))
        angle = torch.as_tensor(2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365.25, dtype=torch.float32)
        month = F.one_hot(torch.as_tensor(days.month.to_numpy() - 1, dtype=torch.int64), 12).float()
        time_of_year = torch.cat([torch.sin(angle)[:, None], torch.cos(angle)[:, None], month], dim=1)
        x = torch.cat([runoff, time_of_year.expand(depth.shape[0], -1, -1)], dim=2)
        return x[:, :, :self.w1.shape[1]]  # 13 inputs for a model trained without the one-hot month

    # -------------------------------------------------------------------------------------------------- correction
    @torch.no_grad()
    def correct_daily(self, depth, days: pd.DatetimeIndex, cells_per_batch: int = 4096) -> np.ndarray:
        """(cells, days) corrected daily depth of (cells, days) ERA5 daily depth at the model's cells, in order."""
        depth = torch.as_tensor(np.asarray(depth), dtype=torch.float32)
        out = torch.empty_like(depth)
        bounds = torch.searchsorted(self.pair_cell, torch.arange(0, depth.shape[0] + cells_per_batch, cells_per_batch))
        for i, start in enumerate(range(0, depth.shape[0], cells_per_batch)):
            part = slice(start, start + cells_per_batch)
            pairs = slice(int(bounds[i]), int(bounds[i + 1]))
            cell, area = self.pair_cell[pairs] - start, self.pair_area[pairs]
            x = self.features(depth[part], days, self.mu[part])[cell]
            h = torch.tanh(torch.einsum('ctf,cfh->cth', x, self.w1[area]) + self.b1[area][:, None, :])
            o_pair = torch.einsum('cth,cho->cto', h, self.w2[area]) + self.b2[area][:, None, :]
            o = torch.zeros(depth[part].shape + (2,)).index_add_(0, cell, self.pair_share[pairs][:, None, None] * o_pair)
            bound = float(self.metadata.get('bound', 0.0))
            base_cap = float(self.metadata.get('base_cap', 0.0))
            floor = float(self.metadata.get('floor', 0.0)) or bound
            m0 = o[..., 0]
            if bound > 1:  # the multiplier between 1/floor and bound
                m0 = torch.where(m0 >= 0, np.log(bound) * torch.tanh(m0 / np.log(bound)),
                                 np.log(floor) * torch.tanh(m0 / np.log(floor)))
            base = base_cap * torch.sigmoid(o[..., 1]) if base_cap else F.softplus(o[..., 1])
            out[part] = depth[part] * torch.exp(m0) + self.mu[part][:, None] * base
        return out.numpy()

    def correct_hourly(self, depth, hours: pd.DatetimeIndex) -> np.ndarray:
        """
        (cells, hours) corrected hourly depth of whole UTC days of (cells, hours) ERA5 hourly depth: each day's hours
        scaled by the day's corrected over ERA5 depth, so each day keeps its corrected mass and its hourly shape, and a
        day of no ERA5 runoff that is given some spreads it evenly over its hours.
        """
        depth = np.asarray(depth, dtype=np.float32)
        n_cells, n_hours = depth.shape
        if n_hours % 24 or hours[0] != hours[0].normalize():
            raise ValueError('hourly depths must be whole UTC days starting at 00:00')
        by_day = depth.reshape(n_cells, -1, 24)
        daily = by_day.sum(axis=2, dtype=np.float64)
        corrected = self.correct_daily(daily, pd.DatetimeIndex(hours[::24]).normalize()).astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(daily > 0, corrected / daily, 0.0)
        spread = np.where(daily > 0, 0.0, corrected / 24)
        return (by_day * ratio[..., None] + spread[..., None]).reshape(n_cells, n_hours).astype(np.float32)


def from_trial(trial_dir: Path, cells_table: Path) -> RunoffCorrection:
    """The batched module of a trial's per-pair export, its repeated area weights collapsed to distinct rows.
    cells_table is the parquet of the ERA5 x_index and y_index of every cell the export's cells index."""
    export = np.load(trial_dir / 'correction.npz')
    if str(export['model']) != 'mlp':
        raise ValueError(f'only the mlp form is supported, not {export["model"]}')
    options = json.loads((trial_dir / 'options.json').read_text())
    if options.get('features', 'base') != 'base':
        raise ValueError(f'only the base features are supported, not {options["features"]}')
    n_pairs = export['pair_cell'].shape[0]
    flat = np.concatenate([export['w1'].reshape(n_pairs, -1), export['b1'], export['w2'].reshape(n_pairs, -1),
                           export['b2']], 1)
    # a cell any of whose models did not train to finite weights is left out, and so left uncorrected
    bad = np.zeros(export['cells'].shape[0], dtype=bool)
    bad[export['pair_cell'][~np.isfinite(flat).all(axis=1)]] = True
    keep = ~bad & np.isfinite(export['mu'])
    position = np.cumsum(keep) - 1
    kept = keep[export['pair_cell']]
    flat, pair_cell, pair_share = flat[kept], position[export['pair_cell'][kept]], export['pair_share'][kept]
    cells, mu = export['cells'][keep], export['mu'][keep]
    n = int(keep.sum())
    rows, pair_area = np.unique(np.ascontiguousarray(flat), axis=0, return_inverse=True)
    n_in, hidden = export['w1'].shape[1], export['w1'].shape[2]  # 25 or 13 inputs; 16, 12, or 8 hidden units
    sizes = [n_in * hidden, hidden, hidden * 2, 2]
    w1, b1, w2, b2 = np.split(rows, np.cumsum(sizes)[:-1], axis=1)
    grid = pd.read_parquet(cells_table).iloc[cells]
    metadata = {'trial': trial_dir.name, 'options': options, 'n_cells': int(n), 'n_areas': int(rows.shape[0]),
                'n_cells_mixed': int((np.bincount(pair_cell, minlength=n) > 1).sum()),
                'n_cells_left_out': int((~keep).sum()),
                'bound': float(options.get('bound', 0.0)), 'base_cap': float(options.get('base_cap', 0.0)),
                'floor': float(options.get('floor', 0.0)),
                'grid': f'{GRID} {GRID_STEP} degree, x_index from 0 degrees east, y_index from 90 degrees north',
                'features': 'log1p(depth/mu) lags 0-7, trailing means 14/30/90 d, sin/cos day of year, month one-hot'}
    return RunoffCorrection(w1.reshape(-1, n_in, hidden), b1, w2.reshape(-1, hidden, 2), b2, pair_cell,
                            pair_area.ravel(), pair_share, mu, grid['x_index'].to_numpy(), grid['y_index'].to_numpy(),
                            metadata).eval()


def export_river_losses(trial_dir: Path) -> pd.DataFrame:
    """
    Every losing river of the trial, from each basin's river_losses.parquet, as one table: the loss the correction was
    trained with, which production routing must apply for the corrected runoff to give the flows it was trained to.
    A losing gauge's reach, the main stem from the gauges directly upstream of it down to its own river, loses

        L(t) = min(p(t) Q(t), cap),    p(t) = sigmoid(a + b cos(2 pi doy / 365.25) + c sin(2 pi doy / 365.25))

    of the flow Q(t) through it, spread over its rivers by their share of the reach's Muskingum k: river r gives up
    1 - (1 - p(t))^share of the flow leaving it, and at most share * cap m3/s. Columns: riverId, gaugeRiverId (the
    reach's gauged river), a, b, c, cap (m3/s), share.
    """
    tables = [pd.read_parquet(path) for path in sorted((trial_dir / 'basins').glob('*/river_losses.parquet'))]
    if not tables:
        return pd.DataFrame(columns=['riverId', 'gaugeRiverId', 'a', 'b', 'c', 'cap', 'share'])
    table = pd.concat(tables, ignore_index=True).sort_values('riverId', ignore_index=True)
    if table['riverId'].duplicated().any():
        raise ValueError(f'{int(table["riverId"].duplicated().sum())} rivers lose water in two basins')
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trial', required=True, help='a trial folder name in work/trials/')
    args = parser.parse_args()
    from rfs_calibration.runoff.config import GLOBAL, TRIALS

    trial_dir = TRIALS / args.trial
    path, losses_path = trial_dir / 'runoff_correction.pt', trial_dir / 'river_losses.parquet'
    for existing in (path, losses_path):
        if existing.exists():
            raise SystemExit(f'{existing} exists; it is only written once, so move it aside to export again')
    model = from_trial(trial_dir, GLOBAL / 'cells.parquet')
    model.save(path)
    print(f'{path}: {model.metadata["n_areas"]:,} area models for {model.metadata["n_cells"]:,} cells '
          f'({model.metadata["n_cells_mixed"]:,} mixing several), {path.stat().st_size / 1e6:.1f} MB')
    losses = export_river_losses(trial_dir)
    losses.to_parquet(losses_path, index=False)
    print(f'{losses_path}: {len(losses):,} losing rivers on {losses["gaugeRiverId"].nunique():,} gauged reaches')


if __name__ == '__main__':
    main()

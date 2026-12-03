"""
Production application of a trained runoff correction: read a year of ERA5 hourly runoff (one <year>.zarr store), correct
every cell the model holds with the PyTorch module on the CPU, and write a store of the same layout, chunks, and
variable that river-route reads unchanged. Cells the model does not hold are copied as they are.

The daily correction reads up to 90 days before each day for its lags, so the last 90 days of the year before are read
from its store. The earliest year of the forcings has none, and the last 90 days of that year itself stand in for them,
as in training (features.first_year_history): 1940 reads October to December 1940. A year whose year before is missing
while an earlier year exists stops the run, since that is a gap in the forcings, not their start.

    python -m rfs_calibration.runoff.models.apply_production --model work/trials/T11_cal-mlp-kge-2pass/runoff_correction.pt \\
        --out work/forcings/T11 --first 2000 --last 2005 --jobs 4
"""

import argparse
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

from rfs_calibration.runoff.config import ERA5
from rfs_calibration.runoff.features import HISTORY_DAYS
from rfs_calibration.runoff.models.production import RunoffCorrection



def correct_year(model_path: str, year: int, out_dir: str, source_dir: str = str(ERA5)) -> str:
    """Write <out_dir>/<year>.zarr, the corrected copy of <source_dir>/<year>.zarr; an existing store is kept."""
    torch.set_num_threads(1)
    started = time.perf_counter()
    source, target = Path(source_dir) / f'{year}.zarr', Path(out_dir) / f'{year}.zarr'
    if target.exists():
        return f'{year}: exists'
    partial = target.with_suffix('.partial.zarr')
    if partial.exists():
        shutil.rmtree(partial)
    shutil.copytree(source, partial)
    model = RunoffCorrection.load(model_path)
    x, y = model.x_index.numpy(), model.y_index.numpy()
    group = zarr.open_group(str(source), mode='r')
    raw = group['ro']
    # ERA5 begins at 07:00 on 1940-01-01, its first accumulations; the hours before a store's first are zeros while
    # correcting, so the model sees whole days, and are dropped again when writing
    unit, origin = group['valid_time'].attrs['units'].split(' since ')
    first_hour = pd.Timestamp(origin) + pd.Timedelta(int(group['valid_time'][0]), unit={'hours': 'h', 'seconds': 's'}[unit])
    if first_hour.year != year:
        raise ValueError(f'{source} starts at {first_hour}, not in {year}')
    lead = int((first_hour - pd.Timestamp(f'{year}-01-01')) / pd.Timedelta(hours=1))
    before_path = Path(source_dir) / f'{year - 1}.zarr'
    if before_path.exists():
        before = zarr.open_group(str(before_path), mode='r')['ro']
    elif earlier := [p.name for p in Path(source_dir).glob('*.zarr') if p.stem.isdigit() and int(p.stem) < year]:
        raise FileNotFoundError(f'{before_path} is missing but {sorted(earlier)[0]} exists: a gap in the forcings')
    else:
        before = raw  # the earliest year: its own last days stand in for the year before
    out = zarr.open_group(str(partial), mode='r+')['ro']
    n_history = HISTORY_DAYS * 24
    hours = pd.date_range(pd.Timestamp(f'{year}-01-01') - pd.Timedelta(hours=n_history),
                          periods=n_history + lead + raw.shape[0], freq='h')
    tiles = pd.DataFrame({'ty': y // 16, 'tx': x // 16, 'i': np.arange(x.shape[0])})
    for (ty, tx), group in tiles.groupby(['ty', 'tx']):
        window = (slice(None), slice(ty * 16, (ty + 1) * 16), slice(tx * 16, (tx + 1) * 16))
        tile = raw[window]
        i = group['i'].to_numpy()
        yy, xx = y[i] - ty * 16, x[i] - tx * 16
        series = np.nan_to_num(tile[:, yy, xx].T, nan=0.0)
        history = before[-n_history:, ty * 16:(ty + 1) * 16, tx * 16:(tx + 1) * 16][:, yy, xx].T
        padding = np.zeros((series.shape[0], lead), dtype=series.dtype)
        series = np.concatenate([np.nan_to_num(history, nan=0.0), padding, series], axis=1)
        corrected = model.subset(i).correct_hourly(series.astype(np.float32), hours)[:, n_history + lead:]
        tile[:, yy, xx] = corrected.T
        out[window] = tile
    partial.rename(target)
    return f'{year}: {model.mu.shape[0]:,} cells in {len(tiles.groupby(["ty", "tx"]))} tiles, ' \
           f'{time.perf_counter() - started:.0f} s'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--jobs', type=int, default=4, help='years corrected at once, one CPU core each')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    years = list(range(args.first, args.last + 1))
    with ProcessPoolExecutor(args.jobs) as pool:
        for message in pool.map(correct_year, [str(args.model)] * len(years), years, [str(args.out)] * len(years)):
            print(message, flush=True)


if __name__ == '__main__':
    main()

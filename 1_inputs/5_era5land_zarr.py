"""
Turn the monthly ERA5-Land runoff files (<root>/<yyyy>/era5land_ro_<yyyy><mm>.nc, see 4_download_era5land.py) into
yearly zarr stores of hourly runoff in the layout of the ERA5 stores, so everything that reads ERA5 reads these alike:

    <out>/<year>.zarr
        ro          (valid_time, latitude, longitude) float32, m, the hourly amount ending at valid_time; NaN over water
        valid_time  int64, hours since <year>-01-01 00:00:00
        latitude    90 to -90, longitude 0 to 359.9, 0.1 degree (1801 x 3600)

ro is chunked by the whole year and 16 x 16 cells, zstd, as ERA5's: reading one place reads only its chunks, where the
monthly files hold one chunk per global hour, so any read decompresses the whole world for every hour. Chunks of only
water are not written.

ERA5-Land accumulates runoff from 00 UTC: the value at 01 UTC is the first hour's, at 02 UTC the first two hours', and
at 00 UTC the whole day before. The amount ending at each hour is its value less the hour before's, but at 01 UTC its
value. A year runs from 00 UTC of 1 January, whose amount needs 23 and 00 UTC from December's file of the year before,
to 23 UTC of 31 December. The first year of the files has no December before, and starts at 01 UTC (1950-01-01 01:00),
as the ERA5 stores start at 1940-01-01 07:00. Rounding leaves tiny negative amounts, set to 0.

A year is held in memory as its land cells only, about 80 GB, and written in bands of 16 latitude rows. A store that
exists is kept; each is written under a .partial name and renamed when complete.

    python 1_inputs/5_era5land_zarr.py --root ~/data/era5land --out ~/data/rfsv3/forcings/era5land --first 1950 \\
        --last 2025 --jobs 4
"""

import argparse
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import zarr
from zarr.codecs import ZstdCodec

BAND = 16
MISSING = -1e30  # the files' missing_value is -9e33
READ = 24  # hours read at once


def month_file(root: Path, year: int, month: int) -> Path:
    return root / f'{year}' / f'era5land_ro_{year}{month:02d}.nc'


def hours_of(dataset: netCDF4.Dataset) -> pd.DatetimeIndex:
    t = dataset['time']
    unit, origin = t.units.split(' since ')
    if not unit.startswith('hour'):
        raise ValueError(f'time in {unit}, not hours')
    return pd.Timestamp(origin) + pd.to_timedelta(np.asarray(t[:], dtype=np.float64), unit='h')


def read_hours(dataset: netCDF4.Dataset, first: int, stop: int, land: tuple[np.ndarray, np.ndarray] | None):
    """(hours, cells) the accumulated runoff of the land cells, NaN where missing."""
    values = dataset['var205'][first:stop]
    values = np.where(values < MISSING, np.nan, values).astype(np.float32)
    return values if land is None else values[:, land[0], land[1]]


def convert(job: dict) -> str:
    year, root, out = job['year'], Path(job['root']), Path(job['out'])
    target = out / f'{year}.zarr'
    if target.exists():
        return f'{year}: exists'
    started = time.perf_counter()
    months = [month_file(root, year, m) for m in range(1, 13)]
    missing = [str(p) for p in months if not p.exists()]
    if missing:
        raise FileNotFoundError(f'{year}: missing {missing}')
    before = month_file(root, year - 1, 12)

    with netCDF4.Dataset(months[0]) as first:
        first.set_auto_mask(False)
        latitude, longitude = first['lat'][:].astype(np.float64), first['lon'][:].astype(np.float64)
        field = read_hours(first, 0, 1, None)[0]
    rows, cols = np.nonzero(np.isfinite(field))  # row-major, so sorted by row
    land = (rows, cols)
    n_land = rows.size

    # the hours of the year, and the accumulated values that give their amounts
    start = pd.Timestamp(year, 1, 1) if before.exists() else pd.Timestamp(year, 1, 1, 1)
    hours = pd.date_range(start, pd.Timestamp(year, 12, 31, 23), freq='h')
    amounts = np.empty((hours.size, n_land), dtype=np.float32)
    previous, previous_hour, filled = None, None, 0
    sources = ([before] if before.exists() else []) + months
    for path in sources:
        with netCDF4.Dataset(path) as dataset:
            dataset.set_auto_mask(False)
            times = hours_of(dataset)
            keep = np.flatnonzero((times >= start - pd.Timedelta(hours=1)) & (times <= hours[-1]))
            if keep.size == 0:
                continue
            if np.any(np.diff(keep) != 1):
                raise ValueError(f'{path}: its hours are not consecutive')
            for i in range(keep[0], keep[-1] + 1, READ):
                stop = min(i + READ, keep[-1] + 1)
                block, block_hours = read_hours(dataset, i, stop, land), times[i:stop]
                for value, hour in zip(block, block_hours, strict=True):
                    if previous_hour is not None and hour - previous_hour != pd.Timedelta(hours=1):
                        raise ValueError(f'{path}: {previous_hour} is followed by {hour}')
                    if hour >= start:
                        if hour.hour == 1:
                            amount = value
                        elif previous is None:
                            raise ValueError(f'{year}: no hour before {hour}')
                        else:
                            amount = value - previous
                        if filled != hours.get_loc(hour):
                            raise ValueError(f'{year}: {hour} out of order')
                        amounts[filled] = np.maximum(amount, 0)
                        filled += 1
                    previous, previous_hour = value, hour
    if filled != hours.size:
        raise ValueError(f'{year}: {filled} of {hours.size} hours read')
    bad = ~np.isfinite(amounts)
    if bad.any():  # a land cell of the first hour without a value later
        raise ValueError(f'{year}: {int(bad.any(axis=0).sum())} land cells miss values in some hours')

    partial = target.with_suffix('.partial.zarr')
    if partial.exists():
        shutil.rmtree(partial)
    group = zarr.open_group(str(partial), mode='w', zarr_format=3)
    group.attrs.update({'source': 'ERA5-Land reanalysis-era5-land runoff (paramId 205), de-accumulated from 00 UTC',
                        'converted_by': '1_inputs/5_era5land_zarr.py', 'Conventions': 'CF-1.7'})
    codec = ZstdCodec(level=0)
    for name, values, attrs in (
        ('latitude', latitude, {'units': 'degrees_north', 'standard_name': 'latitude', 'long_name': 'latitude'}),
        ('longitude', longitude, {'units': 'degrees_east', 'standard_name': 'longitude', 'long_name': 'longitude'}),
    ):
        array = group.create_array(name, shape=values.shape, dtype='float64', chunks=values.shape,
                                   compressors=codec, dimension_names=[name], attributes=attrs)
        array[:] = values
    offsets = ((hours - pd.Timestamp(year, 1, 1)) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
    valid_time = group.create_array('valid_time', shape=offsets.shape, dtype='int64', chunks=offsets.shape,
                                    compressors=codec, dimension_names=['valid_time'],
                                    attributes={'units': f'hours since {year}-01-01 00:00:00', 'calendar':
                                                'proleptic_gregorian', 'standard_name': 'time', 'long_name': 'time'})
    valid_time[:] = offsets
    ro = group.create_array('ro', shape=(hours.size, latitude.size, longitude.size), dtype='float32',
                            chunks=(hours.size, BAND, BAND), compressors=codec, fill_value=np.nan,
                            dimension_names=['valid_time', 'latitude', 'longitude'],
                            attributes={'units': 'm', 'long_name': 'Runoff, hourly amount ending at valid_time',
                                        'standard_name': 'runoff_amount', 'GRIB_paramId': 205})
    bounds = np.searchsorted(rows, np.arange(0, latitude.size + BAND, BAND))
    for b, row in enumerate(range(0, latitude.size, BAND)):
        lo, hi = bounds[b], bounds[b + 1]
        if lo == hi:
            continue  # only water: its chunks keep the fill value, unwritten
        n_rows = min(BAND, latitude.size - row)
        band = np.full((hours.size, n_rows, longitude.size), np.nan, dtype=np.float32)
        band[:, rows[lo:hi] - row, cols[lo:hi]] = amounts[:, lo:hi]
        ro[:, row:row + n_rows, :] = band
    zarr.consolidate_metadata(str(partial))
    partial.rename(target)
    size = sum(f.stat().st_size for f in target.rglob('*') if f.is_file()) / 1e9
    return (f'{year}: {hours.size} hours from {hours[0]}, {n_land:,} land cells, {size:.1f} GB, '
            f'{time.perf_counter() - started:.0f} s')


def main(args: argparse.Namespace) -> None:
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{'year': y, 'root': str(args.root.expanduser()), 'out': str(out)}
            for y in range(args.first, args.last + 1)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for message in pool.map(convert, jobs):
            print(message, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='the yearly folders of the monthly files')
    parser.add_argument('--out', type=Path, required=True, help='the folder of the yearly stores written')
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--jobs', type=int, default=4, help='years at once, about 80 GB of memory each')
    main(parser.parse_args())

"""
Download months of global hourly ERA5-Land runoff from the Copernicus Climate Data Store into the layout of the monthly
files the other months already have (made on ECMWF's machines with cdo from GRIB), so 5_era5land_zarr.py reads them
all alike:

    <root>/<yyyy>/era5land_ro_<yyyy><mm>.nc
        var205 (time, lat, lon) float32    runoff accumulated from 00 UTC of each day, m
        time   hours since <yyyy>-<m>-1 00:00:00, the 01 UTC of the month's first day to 00 UTC of the next month's
        lat    90 to -90, lon 0 to 359.9, 0.1 degree

A month's hours from 01 UTC of the first day to 00 UTC of the first of the next month are two requests: the month's
days at every hour, of which 00 UTC of the first day (the day before's total) is dropped, and 00 UTC of the next first.
Each is downloaded to <root>/downloads/ (kept, so a rerun does not ask again), and the month is written under a .partial
name and renamed when complete. Needs ~/.cdsapirc with the key of a CDS account that has accepted the ERA5-Land licence.

    python 1_inputs/4_download_era5land.py --root ~/data/era5land --months 1992-01
"""

import argparse
import calendar
from pathlib import Path

import cdsapi
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr


def retrieve(client: cdsapi.Client, target: Path, year: int, month: int, days: list[int], hours: list[int]) -> Path:
    if not target.exists():
        partial = target.with_suffix('.partial')
        client.retrieve(
            'reanalysis-era5-land',
            {
                'variable': ['runoff'],
                'year': str(year),
                'month': f'{month:02d}',
                'day': [f'{d:02d}' for d in days],
                'time': [f'{h:02d}:00' for h in hours],
                'data_format': 'netcdf',
                'download_format': 'unarchived',
            },
            str(partial),
        )
        partial.rename(target)
    return target


def accumulated(path: Path) -> xr.DataArray:
    """The runoff of a CDS download, (time, lat, lon), lat from 90 to -90 and lon from 0 to 359.9."""
    data = xr.open_dataset(path)
    name = 'ro' if 'ro' in data else next(iter(data.data_vars))
    values = data[name].rename({'valid_time': 'time', 'latitude': 'lat', 'longitude': 'lon'})
    values = values.squeeze(drop=True) if 'number' in values.dims or 'expver' in values.dims else values
    if 'time' not in values.dims:
        values = values.expand_dims('time')
    values = values.assign_coords(lon=values['lon'] % 360).sortby('lon').sortby('lat', ascending=False)
    return values


def main(args: argparse.Namespace) -> None:
    root = args.root.expanduser()
    downloads = root / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for month in pd.PeriodIndex(args.months, freq='M'):
        target = root / f'{month.year}' / f'era5land_ro_{month.year}{month.month:02d}.nc'
        if target.exists():
            print(f'{target} exists, kept')
            continue
        days = list(range(1, calendar.monthrange(month.year, month.month)[1] + 1))
        nxt = month + 1
        body = retrieve(client, downloads / f'{month.year}_{month.month:02d}.nc', month.year, month.month, days,
                        list(range(24)))
        tail = retrieve(client, downloads / f'{nxt.year}_{nxt.month:02d}_first00.nc', nxt.year, nxt.month, [1], [0])
        values = xr.concat([accumulated(body), accumulated(tail)], dim='time')
        start = pd.Timestamp(month.year, month.month, 1)
        times = pd.DatetimeIndex(values['time'].to_numpy())
        values = values.isel(time=np.flatnonzero(times > start))
        hours = (pd.DatetimeIndex(values['time'].to_numpy()) - start) / pd.Timedelta(hours=1)
        expected = np.arange(1, len(days) * 24 + 1)
        if not np.array_equal(hours, expected) or values.shape[1:] != (1801, 3600):
            raise SystemExit(f'{month}: hours {hours[0]}..{hours[-1]} ({len(hours)}), grid {values.shape[1:]}; '
                             f'expected 1..{expected[-1]} on 1801 x 3600')
        target.parent.mkdir(exist_ok=True)
        partial = target.with_suffix('.nc.partial')
        with netCDF4.Dataset(partial, 'w', format='NETCDF4') as out:
            out.createDimension('time', None)
            out.createDimension('lon', 3600)
            out.createDimension('lat', 1801)
            t = out.createVariable('time', 'f8', ('time',))
            t.units = f'hours since {month.year}-{month.month}-1 00:00:00'
            t[:] = hours
            for name, coordinate, unit in (('lon', values['lon'], 'degrees_east'), ('lat', values['lat'], 'degrees_north')):
                v = out.createVariable(name, 'f8', (name,), zlib=True, shuffle=True, complevel=1)
                v.units = unit
                v[:] = coordinate.to_numpy()
            ro = out.createVariable('var205', 'f4', ('time', 'lat', 'lon'), zlib=True, complevel=4,
                                    chunksizes=(1, 1801, 3600), fill_value=np.float32(-9e33))
            for i in range(values.shape[0]):
                ro[i] = np.nan_to_num(values[i].to_numpy().astype(np.float32), nan=-9e33)
            out.history = f'4_download_era5land.py from the CDS, {pd.Timestamp.now():%Y-%m-%d}'
        partial.rename(target)
        print(f'{target}: {len(hours)} hours, {target.stat().st_size / 1e9:.1f} GB', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='the folder of the yearly folders of monthly files')
    parser.add_argument('--months', nargs='+', required=True, help='yyyy-mm')
    main(parser.parse_args())

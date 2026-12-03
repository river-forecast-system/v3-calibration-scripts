"""
Videos of how the correction changes the forcings, cell by cell, one frame per month:

    <out>_change.mp4                        corrected - raw, mm in the month, every month from first to last
    <out>_relative.mp4                      (corrected - raw) / raw, %, the same months
    <out>_climatology_mean_<panel>.mp4      the 12 calendar months averaged over every year, with a png of each
                                            month in the folder of the same name

and beside each its .csv, a row per frame: over the corrected cells the raw and corrected runoff (mean mm and km³) and
the change, so every frame can be checked by number as well as by eye.

The colours keep their meaning from frame to frame:

    dark slate   water: no raw runoff in any month
    light gray   land the model does not correct
    the scale    the cells the model corrects, binned every 25 (mm or %) up to 200 mm or 100 % either side of zero,
                 yellow to red below and blue to purple above, past the ends darker still; white only for no change
    mid gray     (relative only) a corrected cell with under 0.1 mm of raw runoff in the month, where a % means nothing

The monthly sums of each year are written to <out>_frames/<year>.npz first and read from there after, so the videos
are drawn again without reading the forcings; a year is read in bands of 16 latitude rows, the stores' chunks, both
stores at once: about 1.7 GB per job.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

BAND = 16  # latitude rows of a chunk
MIN_RELATIVE_MM = 0.1  # raw runoff below which the relative change is left blank
STEP, MAX_MM, MAX_PERCENT = 25, 200, 100  # the colour bins
EARTH_RADIUS = 6_371_008.8
WATER, UNCORRECTED, DRY = '#2f3640', '#c8c8c8', '#8c8c8c'


def decode_time(variable) -> pd.DatetimeIndex:
    """The times of a CF time variable stored as integers, '<unit> since <date>'."""
    unit, origin = variable.attrs['units'].split(' since ')
    return pd.Timestamp(origin) + pd.to_timedelta(variable[:], unit={'hours': 'h', 'seconds': 's', 'days': 'D'}[unit])


def sum_year(year: int, raw_dir: Path, corrected_dir: Path, frames: Path) -> str:
    """<frames>/<year>.npz: the raw and corrected runoff summed over each month, mm, (12, lat, lon)."""
    path = frames / f'{year}.npz'
    if path.exists():
        return f'{year}: exists'
    began = time.time()
    raw = zarr.open_group(str(raw_dir / f'{year}.zarr'), mode='r')
    corrected = zarr.open_group(str(corrected_dir / f'{year}.zarr'), mode='r')['ro']
    months = decode_time(raw['valid_time']).to_period('M')
    first = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    raw = raw['ro']
    if raw.shape != corrected.shape:
        raise ValueError(f'{year}: the raw store is {raw.shape} and the corrected store {corrected.shape}')
    sums = {name: np.zeros((first.size, *raw.shape[1:]), dtype=np.float32) for name in ('raw', 'corrected')}
    for row in range(0, raw.shape[1], BAND):
        rows = slice(row, row + BAND)
        for name, store in (('raw', raw), ('corrected', corrected)):
            band = np.nan_to_num(store[:, rows, :], nan=0.0)
            sums[name][:, rows, :] = np.add.reduceat(band, first, axis=0, dtype=np.float64) * 1000
    partial = path.with_suffix('.partial.npz')
    np.savez_compressed(partial, starts=months[first].to_timestamp().to_numpy(), **sums)
    partial.rename(path)
    return f'{year}: {time.time() - began:.0f} s'


def relative_change(raw: np.ndarray, change: np.ndarray) -> np.ndarray:
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(raw >= MIN_RELATIVE_MM, 100 * change / raw, np.nan)


def months(frames: Path, years: list[int]):
    """Each month: its label, its csv key, and its raw and corrected sums and relative change."""
    for year in years:
        with np.load(frames / f'{year}.npz') as f:
            starts, raw_sums, corrected_sums = pd.DatetimeIndex(f['starts']), f['raw'], f['corrected']
        for start, raw, corrected in zip(starts, raw_sums, corrected_sums, strict=True):
            yield start.strftime('%B %Y'), start.date(), raw, corrected, relative_change(raw, corrected - raw)


def climatology(frames: Path, years: list[int]):
    """The 12 calendar months, each the mean over every year of the raw and corrected runoff, and the mean change
    over the mean raw."""
    raw, corrected = (sum(np.load(frames / f'{y}.npz')[name].astype(np.float64) for y in years) / len(years)
                      for name in ('raw', 'corrected'))  # (12, lat, lon)
    for m in range(12):
        month = pd.Timestamp(2000, m + 1, 1).strftime('%B')
        yield (f'{month}, mean of {years[0]}-{years[-1]}', month, raw[m], corrected[m],
               relative_change(raw[m], corrected[m] - raw[m]))


def colour_bins(top: float):
    """Edges every STEP from -top to top, the norm binning by them, and a colour per bin, none of them white."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

    positive = np.arange(STEP, top + STEP / 2, STEP)
    bounds = np.concatenate([-positive[::-1], [0.0], positive])
    warm = plt.get_cmap('YlOrRd')(np.linspace(0.12, 1.0, positive.size))[::-1]
    cool = LinearSegmentedColormap.from_list(
        'blue-purple', ['#a6cee3', '#4a90d9', '#1f4fb4', '#5a3aa8', '#6a1b9a', '#3f0060']
    )(np.linspace(0, 1, positive.size))
    cmap = ListedColormap(np.concatenate([warm, cool]))
    cmap.set_under('#3d0010')
    cmap.set_over('#1e0033')
    return bounds, BoundaryNorm(bounds, cmap.N), cmap


def draw(frames, out: Path, panel: str, raw_name: str, grid: dict, fps: float, png: bool) -> None:
    """One video of panel ('change' or 'relative') over frames, and its csv."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    shift, extent, area, held, land = grid['shift'], grid['extent'], grid['area'], grid['held'], grid['land']
    relative = panel == 'relative'
    title = f'(corrected - {raw_name}) / {raw_name}' if relative else f'corrected - {raw_name}'
    bounds, norm, cmap = colour_bins(MAX_PERCENT if relative else MAX_MM)
    fig, ax = plt.subplots(figsize=(19.2, 9.2), dpi=100, layout='constrained')
    ax.set_facecolor(WATER)
    blank = np.full(land.shape, np.nan)
    ax.imshow(np.roll(np.where(land & ~held, 0.0, np.nan), shift, axis=1), cmap=ListedColormap([UNCORRECTED]),
              extent=extent, interpolation='nearest', vmin=0, vmax=1)
    dry_image = ax.imshow(blank, cmap=ListedColormap([DRY]), extent=extent, interpolation='nearest', vmin=0, vmax=1)
    image = ax.imshow(blank, cmap=cmap, norm=norm, extent=extent, interpolation='nearest')
    zero_image = ax.imshow(blank, cmap=ListedColormap(['#ffffff']), extent=extent, interpolation='nearest', vmin=0,
                           vmax=1)
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xticks([])
    ax.set_yticks([])
    # a change can not fall below -100 %, no runoff, so the relative scale extends above only
    bar = fig.colorbar(image, ax=ax, orientation='horizontal', shrink=0.6, pad=0.02, aspect=40,
                       extend='max' if relative else 'both', ticks=bounds, spacing='uniform')
    bar.ax.set_xticklabels([f'{b:g}' for b in bounds])
    bar.set_label('%' if relative else 'mm per month', fontsize=12)
    keys = [Patch(facecolor=WATER, edgecolor='0.5', label='water'),
            Patch(facecolor=UNCORRECTED, edgecolor='0.5', label='land not corrected'),
            Patch(facecolor='#ffffff', edgecolor='0.5', label='corrected, no change')]
    if relative:
        keys.append(Patch(facecolor=DRY, edgecolor='0.5', label=f'corrected, under {MIN_RELATIVE_MM} mm of {raw_name}'))
    ax.legend(handles=keys, loc='lower left', fontsize=11, framealpha=0.9)
    heading = fig.suptitle('', fontsize=16)

    png_dir = out.with_suffix('') if png else None
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, codec='libx264', bitrate=-1, extra_args=['-pix_fmt', 'yuv420p', '-crf', '20'])
    rows = []
    with writer.saving(fig, str(out), dpi=100):
        for n, (label, key, raw, corrected, rel) in enumerate(frames):
            change = corrected - raw
            dry = np.where(held & (raw < MIN_RELATIVE_MM), 0.0, np.nan) if relative else blank
            zero = np.where(held & (change == 0) & np.isnan(dry), 0.0, np.nan)
            dry_image.set_data(np.roll(dry, shift, axis=1))
            zero_image.set_data(np.roll(zero, shift, axis=1))
            image.set_data(np.roll(np.where(held, rel if relative else change, np.nan), shift, axis=1))
            raw_km3, corrected_km3 = (float((x * area)[held].sum() / 1e6) for x in (raw, corrected))
            percent = 100 * (corrected_km3 - raw_km3) / raw_km3 if raw_km3 else float('nan')
            heading.set_text(f'{label}    corrected cells: {raw_name} {raw_km3:,.1f} km$^3$, corrected '
                             f'{corrected_km3:,.1f} km$^3$ ({percent:+.1f}%)')
            writer.grab_frame()
            if png_dir:
                fig.savefig(png_dir / f'{n + 1:02d}_{key}.png', dpi=100)
            rows.append({'period': key, 'cells': int(held.sum()), 'raw_mean_mm': float(raw[held].mean()),
                         'corrected_mean_mm': float(corrected[held].mean()), 'raw_km3': raw_km3,
                         'corrected_km3': corrected_km3, 'change_km3': corrected_km3 - raw_km3,
                         'change_percent': percent})
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.with_suffix('.csv'), index=False)


def difference_videos(raw_dir: Path, raw_name: str, corrected_dir: Path, model_path: Path, first: int, last: int,
                      jobs: int) -> None:
    """Every video of the module docstring, named after corrected_dir; each written once."""
    years = list(range(first, last + 1))
    frames = corrected_dir.with_name(f'{corrected_dir.name}_frames')
    frames.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        for message in pool.map(sum_year, years, [raw_dir] * len(years), [corrected_dir] * len(years),
                                [frames] * len(years)):
            print(message, flush=True)

    coordinates = zarr.open_group(str(raw_dir / f'{first}.zarr'), mode='r')
    latitude, longitude = coordinates['latitude'][:], coordinates['longitude'][:]
    step = float(abs(latitude[1] - latitude[0]))
    top, bottom = (np.radians(np.clip(latitude + s * step / 2, -90, 90)) for s in (1, -1))
    state = torch.load(model_path, map_location='cpu', weights_only=True)['state']
    held = np.zeros((latitude.size, longitude.size), dtype=bool)
    held[state['y_index'].numpy(), state['x_index'].numpy()] = True
    land = np.zeros_like(held)  # every cell with raw runoff in some month, so the land drawn does not change
    for year in years:
        with np.load(frames / f'{year}.npz') as f:
            land |= (f['raw'] > 0).any(axis=0)
    grid = {'shift': int(np.searchsorted(longitude, 180.0)),  # 0..360 to -180..180
            'extent': (-180 - step / 2, 180 - step / 2, latitude[-1] - step / 2, latitude[0] + step / 2),
            'area': (EARTH_RADIUS**2 * np.radians(step) * (np.sin(top) - np.sin(bottom)) / 1e6)[:, None],
            'held': held, 'land': land}

    for panel in ('change', 'relative'):
        out = corrected_dir.with_name(f'{corrected_dir.name}_{panel}.mp4')
        if not out.exists():
            draw(months(frames, years), out, panel, raw_name, grid, fps=12, png=False)
            print(f'{out}: written', flush=True)
        out = corrected_dir.with_name(f'{corrected_dir.name}_climatology_mean_{panel}.mp4')
        if not out.exists():
            draw(climatology(frames, years), out, panel, raw_name, grid, fps=1, png=True)
            print(f'{out}: written', flush=True)

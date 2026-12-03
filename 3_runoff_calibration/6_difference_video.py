"""
Make a video of how the runoff correction changes ERA5, cell by cell, through time: one frame per --period (day, week,
or month), of one map, --panel,

    change     corrected - ERA5, the runoff the correction adds (blue) or removes (red), mm in the period
    relative   (corrected - ERA5) / ERA5, the same change relative to ERA5's runoff, % (cells with under 0.1 mm of
               ERA5 runoff in the period are left blank, where a ratio means nothing)
    both       the two side by side, smaller

The colours do not change their meaning from frame to frame:

    dark slate   water: no ERA5 runoff in any period of the video
    light gray   land the model does not correct, the same cells in every frame
    the scale    the cells the model corrects; white on it is a change near zero
    mid gray     (relative only) a corrected cell with under 0.1 mm of ERA5 runoff in the period, where a % means
                 nothing: dry seasons and frozen winters, which come and go Both colour scales are fixed over the
whole video, so frames compare with each other, and binned into intervals of --step (25 by default, mm on the change and % on the relative change) up to --max either
side of zero (--relative-max, 100, on the relative change), yellow to red below and blue to purple above; values past --max take the end colours. Only a change of exactly zero is
white.

    python 3_runoff_calibration/6_difference_video.py --raw $ERA5 --corrected $CORRECTED_ERA5 \\
        --model $RUNOFF_WORK/trials/$RUNOFF_TRIAL/runoff_correction.pt --first 1940 --last 2024 \\
        --out $CALIBRATION/forcings/era5_corrected_difference_monthly.mp4

Beside the video it writes <out>.csv, a row for each frame: the period, and over the corrected cells the ERA5 and
corrected runoff (mean mm and km3) and the change, so every frame can be checked by number as well as by eye.

The sums of each year are written to <out stem>_frames/<year>.npz first and read from there after, so the video can
be drawn again (another scale, fps or layout) without reading the forcings again; delete a year's file to sum it
again. A year is read in bands of 16 latitude rows, the stores' chunks, both stores at once: about 1.7 GB per job.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

BAND = 16  # latitude rows of a chunk
MIN_RELATIVE_MM = 0.1  # ERA5 runoff below which the relative change is left blank
EARTH_RADIUS = 6_371_008.8


def period_starts(hours: pd.DatetimeIndex, period: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """The first hour of each period in the year's hours, and the periods' start dates."""
    labels = hours.to_period({'day': 'D', 'week': 'W-SUN', 'month': 'M'}[period])
    first = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    return first, pd.DatetimeIndex(hours[first]).normalize()


def decode_time(variable) -> pd.DatetimeIndex:
    """The times of a CF time variable stored as integers, '<unit> since <date>'."""
    unit, origin = variable.attrs['units'].split(' since ')
    return pd.Timestamp(origin) + pd.to_timedelta(variable[:], unit={'hours': 'h', 'seconds': 's', 'days': 'D'}[unit])


def sum_year(job: dict) -> str:
    """Write <frames>/<year>.npz: the ERA5 and corrected runoff summed over each period, in mm, (periods, lat, lon)."""
    year, began = job['year'], time.time()
    path = Path(job['frames']) / f'{year}.npz'
    if path.exists():
        return f'{year}: exists'
    raw = zarr.open_group(str(Path(job['raw']) / f'{year}.zarr'), mode='r')
    corrected = zarr.open_group(str(Path(job['corrected']) / f'{year}.zarr'), mode='r')['ro']
    hours = decode_time(raw['valid_time'])
    first, starts = period_starts(hours, job['period'])
    raw = raw['ro']
    if raw.shape != corrected.shape:
        raise ValueError(f'{year}: ERA5 is {raw.shape} and the corrected store {corrected.shape}')
    n_lat, n_lon = raw.shape[1:]
    sums = {name: np.zeros((len(first), n_lat, n_lon), dtype=np.float32) for name in ('raw', 'corrected')}
    for row in range(0, n_lat, BAND):
        rows = slice(row, min(row + BAND, n_lat))
        for name, store in (('raw', raw), ('corrected', corrected)):
            band = np.nan_to_num(store[:, rows, :], nan=0.0)
            sums[name][:, rows, :] = np.add.reduceat(band, first, axis=0, dtype=np.float64) * 1000
    partial = path.with_suffix('.partial.npz')
    np.savez_compressed(partial, starts=starts.to_numpy(), **sums)
    partial.rename(path)
    return f'{year}: {len(first)} {job["period"]}s, {time.time() - began:.0f} s'


def model_cells(model: Path | None, shape: tuple[int, int]) -> np.ndarray | None:
    """(lat, lon) True at the cells the model corrects, or None without --model."""
    if model is None:
        return None
    import torch

    state = torch.load(model, map_location='cpu', weights_only=True)['state']
    held = np.zeros(shape, dtype=bool)
    held[state['y_index'].numpy(), state['x_index'].numpy()] = True
    return held


def cell_area_km2(latitude: np.ndarray, step: float) -> np.ndarray:
    """(lat, 1) the area of a cell of each row, km2, the poles' rows half cells."""
    top = np.radians(np.clip(latitude + step / 2, -90, 90))
    bottom = np.radians(np.clip(latitude - step / 2, -90, 90))
    return (EARTH_RADIUS**2 * np.radians(step) * (np.sin(top) - np.sin(bottom)) / 1e6)[:, None]


def main(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import ListedColormap

    frames_dir = args.frames or args.out.with_name(f'{args.out.stem}_frames')
    frames_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(args.first, args.last + 1))
    jobs = [{'year': y, 'raw': str(args.raw), 'corrected': str(args.corrected), 'frames': str(frames_dir),
             'period': args.period} for y in years]
    with ProcessPoolExecutor(args.jobs) as pool:
        for message in pool.map(sum_year, jobs):
            print(message, flush=True)

    coordinates = zarr.open_group(str(args.raw / f'{years[0]}.zarr'), mode='r')
    latitude, longitude = coordinates['latitude'][:], coordinates['longitude'][:]
    shift = int(np.searchsorted(longitude, 180.0))  # 0..360 to -180..180
    step = float(abs(latitude[1] - latitude[0]))
    extent = (-180 - step / 2, 180 - step / 2, latitude[-1] - step / 2, latitude[0] + step / 2)
    area = cell_area_km2(latitude, step)
    held = model_cells(args.model, (latitude.size, longitude.size))
    # land: every cell with ERA5 runoff in some period of the video, so the land drawn does not change with the season
    land = np.zeros((latitude.size, longitude.size), dtype=bool)
    for year in years:
        with np.load(frames_dir / f'{year}.npz') as f:
            land |= (f['raw'] > 0).any(axis=0)

    from matplotlib.colors import BoundaryNorm

    def binned(step: float, top: float) -> tuple[np.ndarray, BoundaryNorm, ListedColormap]:
        """Edges every step from -top to top, the norm that bins by them, and a colour per bin, reds below zero and
        blues above, none of them white (a change of exactly zero is drawn white on its own), the ends past +-top
        darker still."""
        positive = np.arange(step, top + step / 2, step)
        bounds = np.concatenate([-positive[::-1], [0.0], positive])
        k = positive.size
        from matplotlib.colors import LinearSegmentedColormap

        # below zero yellow next to it to red farthest; above zero blue next to it to purple farthest
        warm = plt.get_cmap('YlOrRd')(np.linspace(0.12, 1.0, k))[::-1]
        cool = LinearSegmentedColormap.from_list(
            'blue-purple', ['#a6cee3', '#4a90d9', '#1f4fb4', '#5a3aa8', '#6a1b9a', '#3f0060'])(np.linspace(0, 1, k))
        cmap = ListedColormap(np.concatenate([warm, cool]))
        cmap.set_under('#3d0010')
        cmap.set_over('#1e0033')
        return bounds, BoundaryNorm(bounds, cmap.N), cmap

    print(f'bins: every {args.step:g} to +-{args.max:g} mm, +-{args.relative_max:g} %', flush=True)
    panels = {
        'change': (f'corrected - {args.raw_name}', binned(args.step, args.max), f'mm per {args.period}'),
        # a change can not fall below -100 %, no runoff, so the relative scale stops there below zero
        'relative': (f'(corrected - {args.raw_name}) / {args.raw_name}', binned(args.step, args.relative_max), '%'),
    }
    zero_colour = ListedColormap(['#ffffff'])
    shown = list(panels) if args.panel == 'both' else [args.panel]
    # one map fills a 1920 x 920 frame, the map's shape with its title and scale; two side by side share it
    figsize = (16, 4.3) if args.panel == 'both' else (19.2, 9.2)
    fig, axes = plt.subplots(1, len(shown), figsize=figsize, dpi=args.dpi, layout='constrained', squeeze=False)
    from matplotlib.patches import Patch

    WATER, UNCORRECTED, DRY = '#2f3640', '#c8c8c8', '#8c8c8c'
    gray, dark = ListedColormap([UNCORRECTED]), ListedColormap([DRY])
    images = []
    for ax, (title, (bounds, norm, cmap), unit) in zip(axes[0], [panels[name] for name in shown], strict=True):
        ax.set_facecolor(WATER)
        cells_fixed = held if held is not None else land
        ax.imshow(np.roll(np.where(land & ~cells_fixed, 0.0, np.nan), shift, axis=1), cmap=gray, extent=extent,
                  interpolation='nearest', vmin=0, vmax=1)
        background = ax.imshow(np.full((latitude.size, longitude.size), np.nan), cmap=dark, extent=extent,
                               interpolation='nearest', vmin=0, vmax=1)
        image = ax.imshow(np.full((latitude.size, longitude.size), np.nan), cmap=cmap, norm=norm, extent=extent,
                          interpolation='nearest')
        zero = ax.imshow(np.full((latitude.size, longitude.size), np.nan), cmap=zero_colour, extent=extent,
                         interpolation='nearest', vmin=0, vmax=1)
        ax.set_title(title, fontsize=14 if len(shown) == 1 else 10)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 85)
        ax.set_xticks([])
        ax.set_yticks([])
        extend = 'max' if title.startswith('(') and args.relative_max >= 100 else 'both'
        bar = fig.colorbar(image, ax=ax, orientation='horizontal', shrink=0.6, pad=0.02, aspect=40, extend=extend,
                           ticks=bounds, spacing='uniform')
        bar.ax.set_xticklabels([f'{b:g}' for b in bounds])
        bar.set_label(unit, fontsize=12 if len(shown) == 1 else 10)
        keys = [Patch(facecolor=WATER, edgecolor='0.5', label='water'),
                Patch(facecolor=UNCORRECTED, edgecolor='0.5', label='land not corrected'),
                Patch(facecolor='#ffffff', edgecolor='0.5', label='corrected, no change')]
        if title.startswith('('):
            keys.append(Patch(facecolor=DRY, edgecolor='0.5', label=f'corrected, under {MIN_RELATIVE_MM} mm of {args.raw_name}'))
        ax.legend(handles=keys, loc='lower left', fontsize=11 if len(shown) == 1 else 8, framealpha=0.9)
        images.append((background, image, zero))
    heading = fig.suptitle('', fontsize=16 if len(shown) == 1 else 12)

    rows = []
    writer = FFMpegWriter(fps=args.fps, codec='libx264', bitrate=-1,
                          extra_args=['-pix_fmt', 'yuv420p', '-crf', '20'],
                          metadata={'title': f'runoff correction: {args.corrected.name} - {args.raw.name}',
                                    'comment': f'model {args.model}' if args.model else ''})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def periods():
        """Each frame: its label, the key of its csv row, and its ERA5, corrected, change and relative change maps."""
        for year in years:
            with np.load(frames_dir / f'{year}.npz') as f:
                starts, raw_sums, corrected_sums = pd.DatetimeIndex(f['starts']), f['raw'], f['corrected']
            for i, start in enumerate(starts):
                raw, corrected = raw_sums[i], corrected_sums[i]
                change = corrected - raw
                with np.errstate(divide='ignore', invalid='ignore'):
                    relative = np.where(raw >= MIN_RELATIVE_MM, 100 * change / raw, np.nan)
                label = start.strftime({'day': '%Y-%m-%d', 'week': 'week of %Y-%m-%d', 'month': '%B %Y'}[args.period])
                yield label, start.date(), raw, corrected, change, relative
            print(f'{year}: drawn', flush=True)

    def climatology():
        """The 12 calendar months over every year: --climatology mean, the mean ERA5, corrected and change of the
        month, and the mean change over the mean ERA5; or median, the median of each, and the median of the years'
        relative changes (of the years with at least MIN_RELATIVE_MM of ERA5 that month)."""
        stacks = {'raw': [], 'corrected': []}
        for year in years:
            with np.load(frames_dir / f'{year}.npz') as f:
                months = pd.DatetimeIndex(f['starts']).month
                if not np.array_equal(months, np.arange(1, 13)):
                    raise ValueError(f'{year}: the frames are not the 12 months; the climatology needs --period month')
                stacks['raw'].append(f['raw'])
                stacks['corrected'].append(f['corrected'])
        raw_all, corrected_all = np.stack(stacks['raw']), np.stack(stacks['corrected'])  # (years, 12, lat, lon)
        del stacks
        span = f'{years[0]}-{years[-1]}'
        for m in range(12):
            raw_m, corrected_m = raw_all[:, m], corrected_all[:, m]
            change_m = corrected_m - raw_m
            if args.climatology == 'mean':
                raw, corrected, change = raw_m.mean(0), corrected_m.mean(0), change_m.mean(0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    relative = np.where(raw >= MIN_RELATIVE_MM, 100 * change / raw, np.nan)
            else:
                raw, corrected, change = np.median(raw_m, 0), np.median(corrected_m, 0), np.median(change_m, 0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    yearly = np.where(raw_m >= MIN_RELATIVE_MM, 100 * change_m / raw_m, np.nan)
                    relative = np.nanmedian(yearly, axis=0)
            month = pd.Timestamp(2000, m + 1, 1).strftime('%B')
            print(f'{month}: drawn', flush=True)
            yield f'{month}, {args.climatology} of {span}', month, raw, corrected, change, relative

    png_dir = args.out.with_suffix('') if args.png else None
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(args.out), dpi=args.dpi):
        for n, (label, key, raw, corrected, change, relative) in enumerate(
                climatology() if args.climatology else periods()):
                cells = held if held is not None else change != 0
                dry = np.where(cells & (raw < MIN_RELATIVE_MM), 0.0, np.nan)
                none = np.full(raw.shape, np.nan)
                values_of = {'change': (change, none), 'relative': (relative, dry)}
                exactly_zero = np.roll(np.where(cells & (change == 0) & (raw >= 0), 0.0, np.nan), shift, axis=1)
                for (background, image, zero), (values, under) in zip(images, [values_of[name] for name in shown],
                                                                      strict=True):
                    background.set_data(np.roll(under, shift, axis=1))
                    zero.set_data(exactly_zero if under is none else np.where(np.isnan(np.roll(under, shift, axis=1)),
                                                                             exactly_zero, np.nan))
                    image.set_data(np.roll(np.where(cells, values, np.nan), shift, axis=1))
                raw_km3 = float((raw * area)[cells].sum() / 1e6)
                corrected_km3 = float((corrected * area)[cells].sum() / 1e6)
                percent = 100 * (corrected_km3 - raw_km3) / raw_km3 if raw_km3 else float('nan')
                heading.set_text(f'{label}    corrected cells: {args.raw_name} {raw_km3:,.1f} km$^3$, corrected '
                                 f'{corrected_km3:,.1f} km$^3$ ({percent:+.1f}%)')
                writer.grab_frame()
                if png_dir:
                    fig.savefig(png_dir / f'{n + 1:02d}_{key}.png', dpi=args.dpi)
                rows.append({'period': key, 'cells': int(cells.sum()),
                             'era5_mean_mm': float(raw[cells].mean()), 'corrected_mean_mm': float(corrected[cells].mean()),
                             'era5_km3': raw_km3, 'corrected_km3': corrected_km3,
                             'change_km3': corrected_km3 - raw_km3, 'change_percent': percent})
    pd.DataFrame(rows).to_csv(args.out.with_suffix('.csv'), index=False)
    print(f'{args.out}: {len(rows)} frames, {len(rows) / args.fps:.0f} s; numbers in {args.out.with_suffix(".csv")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw', type=Path, required=True, help='the ERA5 stores, <year>.zarr')
    parser.add_argument('--raw-name', default='ERA5', help='what the raw stores are called in the labels')
    parser.add_argument('--corrected', type=Path, required=True, help='the corrected stores of 5_correct_forcings.py')
    parser.add_argument('--model', type=Path, help='the runoff_correction.pt, to mark the cells it corrects')
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--period', choices=('day', 'week', 'month'), default='month', help='what one frame sums')
    parser.add_argument('--out', type=Path, required=True, help='the .mp4 written')
    parser.add_argument('--panel', choices=('change', 'relative', 'both'), default='change',
                        help='the map drawn: the change in mm, the change in %%, or both side by side')
    parser.add_argument('--frames', type=Path,
                        help='the folder of the cached sums of each year, default <out stem>_frames; the same sums '
                        'serve every --panel, so point each video of one correction at one folder')
    parser.add_argument('--climatology', choices=('mean', 'median'),
                        help='instead of every period, the 12 calendar months over --first to --last, their mean or '
                        'median (needs --period month)')
    parser.add_argument('--png', action='store_true', help='also write each frame as a png, in a folder named <out stem>')
    parser.add_argument('--fps', type=float, default=12)
    parser.add_argument('--dpi', type=int, default=100, help='with one panel, 100 makes a 1920 x 920 video')
    parser.add_argument('--step', type=float, default=25, help='the width of a colour bin, mm or %%')
    parser.add_argument('--max', type=float, default=200, help='the last bin edge either side of zero of the change, mm')
    parser.add_argument('--relative-max', type=float, default=100,
                        help='the last bin edge either side of zero of the relative change, %%; above it the end colour')
    parser.add_argument('--jobs', type=int, default=4, help='years summed at once, about 1.7 GB each')
    args = parser.parse_args()
    for name in ('raw', 'corrected', 'model', 'out', 'frames'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    main(args)

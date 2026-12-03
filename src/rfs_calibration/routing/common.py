"""
What the routing calibration scripts share: reading the gauges, the hydrography's river attributes and lakes, cutting the
network and grid weights to the rivers upstream of the gauges, holding a period's runoff in memory, the celerity
equations and their factors, and the scores. Moved here from the experiment scripts of the calibration phases
(calibrate_k_x, calibrate_k_incremental, calibrate_k_search, validate_era5, compare_kge and calibrate_watersheds of
rfs-v3-scripts' 1_prepare_inputs/5_routing_calibration), whose production scripts imported them from one another.

Every script reads the hydrography (--hydrography) and the routing folder (--routing) that 1_inputs/ writes:

    routing/global/routing_reference.parquet     the network, with the reference k (0.5 m/s) and x (0.2)
    routing/global/gridweights_<grid>_global.nc  the grid weights, ERA5 or ROUTING_GRID, in the network's order
"""

import argparse
import glob
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import river_route as rr
from river_route import metrics
from river_route.calibration import CelerityFactor, HeldRunoff, Observations, PiecewiseParameterization
from river_route.network import streams

from rfs_calibration.routing.gauge_db import daily_means, query, read_gauges

logger = logging.getLogger('rfs_calibration.routing')

# the routing files 1_inputs/ writes, which every calibration reads
REFERENCE_NETWORK = 'routing_reference.parquet'
REFERENCE_CELERITY = 0.5  # m/s, the celerity of the reference k, the v3 network every fit is compared with
REFERENCE_X = 0.2


def reference_network(routing: Path) -> Path:
    """The global network with the reference k and x, in riverIndex order."""
    return routing / 'global' / REFERENCE_NETWORK


def global_weights(routing: Path) -> Path:
    """The global grid weights of the forcing's grid, in the order of the reference network: ERA5's, or with
    ROUTING_GRID set, that grid's (ERA5Land). A basin's inputs folder keeps the weights it was cut with, so each grid
    needs inputs folders of its own."""
    return routing / 'global' / f'gridweights_{os.environ.get("ROUTING_GRID", "ERA5")}_global.nc'

# ----------------------------------------------------------------------------------------------------
# from calibrate_k_x.py
# ----------------------------------------------------------------------------------------------------
AREA_BINS_KM2 = (0, 100, 1e3, 1e4, 1e5, 1e6, np.inf)

def prepare(args: argparse.Namespace) -> None:
    """Write the gauges in the scored period, the network upstream of them, and its grid weights, unless written."""
    inputs = args.inputs
    gauges_dir, network_file, weights_file = inputs / 'gauges', inputs / 'network.parquet', inputs / 'gridweights.nc'
    if not (gauges_dir / 'observed.parquet').exists():
        logger.info('Reading the gauges from the gauge database')
        river_ids = pd.read_parquet(reference_network(args.routing), columns=['riverId'])['riverId']
        gauges = read_gauges(args.gauges, river_ids.to_numpy(), args.score_start, args.end, min_days=args.min_days)
        gauges.to_parquet(gauges_dir)
        logger.info(f'{gauges.locations.shape[0]} gauges on {gauges.locations["riverId"].nunique()} rivers')
    if not network_file.exists() or not weights_file.exists():
        if network_file.exists() or weights_file.exists():
            raise FileExistsError(f'only one of {network_file} and {weights_file} exists; move it aside to rebuild')
        logger.info('Cutting the network and grid weights to the rivers upstream of the gauges')
        gauges = Observations.from_parquet(gauges_dir)
        streams.subset_network_to_rivers(
            gauges.river_ids,
            reference_network(args.routing),
            network_file,
            global_weights(args.routing),
            weights_file,
        )
    return

def timing_by_area(area_km2: np.ndarray, scored: np.ndarray, lags: dict[str, np.ndarray]) -> str:
    """The count, median lag, and mean absolute lag of the scored gauges in each band of drainage area, as text, for
    each named (gauges,) array of lags."""
    bands = pd.cut(area_km2, AREA_BINS_KM2)
    lines = [f'  {"area km2":>22}  {"gauges":>6}' + ''.join(f'  {name[-22:]:>22}' for name in lags)]
    lines.append(f'  {"":>22}  {"":>6}' + ''.join(f'  {"median lag, mean |lag|":>22}' for _ in lags))
    for band in bands.categories:
        in_band = scored & (bands == band)
        row = f'  {str(band):>22}  {int(in_band.sum()):>6}'
        for gauge_lags in lags.values():
            lag = gauge_lags[in_band]
            row += f'  {np.nanmedian(lag):>+10.2f}, {np.nanmean(np.abs(lag)):>10.2f}' if lag.size else f'  {"":>22}'
        lines.append(row)
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------------
# from calibrate_k_incremental.py
# ----------------------------------------------------------------------------------------------------
def load(args: argparse.Namespace, inputs: Path, start: str, score_start: str, end: str):
    """The network, gauges, river attributes, and held runoff of one folder of prepared inputs."""
    period = argparse.Namespace(**{**vars(args), 'inputs': inputs, 'score_start': score_start, 'end': end})
    inputs.mkdir(parents=True, exist_ok=True)
    prepare(period)
    network = rr.Network(inputs / 'network.parquet')
    gauges = Observations.from_parquet(inputs / 'gauges')
    grid = rr.GridRunoff(inputs / 'gridweights.nc', var_x='longitude', var_y='latitude', var_t='valid_time')
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    # the yearly runoff stores, <year>.zarr, of the forcing the grid weights are for
    forcings = Path(args.forcings).expanduser()
    stores = [forcings / f'{year}.zarr' for year in years]
    runoff = HeldRunoff.from_grid(grid, [store for store in stores if store.exists()], start, end)
    return network, gauges, runoff

def informative(lag: np.ndarray, correlation: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """The gauges whose baseline has a clear correlation peak inside the range of lags searched."""
    return (correlation >= args.min_baseline_correlation) & (np.abs(lag) < args.max_lag_days - 0.5)


# ----------------------------------------------------------------------------------------------------
# from calibrate_k_search.py
# ----------------------------------------------------------------------------------------------------
CLIMATE_ZONES = ('tropical', 'temperate', 'boreal')

def read_metadata(hydrography: Path) -> tuple[pd.DataFrame, set[int]]:
    """The river attributes of the hydrography and the riverIds of the reaches that are lakes."""
    metadata = pd.concat(
        pd.read_parquet(path, columns=['riverId', 'DSContArea', 'Length', 'TDXHydroRegion', 'lat'])
        for path in glob.glob(str(hydrography / 'region=*/metadata_*.parquet'))
    )
    lakes = set()
    for path in glob.glob(str(hydrography / 'region=*/mods/lake_edits.json')):
        lakes.update(int(river) for river in json.loads(Path(path).read_text()))
    return metadata, lakes

def factors_for(names: list[str], river_ids: np.ndarray, metadata: pd.DataFrame, lakes: set[int], split_km2=(1e4,)):
    """The factors of the rivers of a network, in network order, with levels that are the same for every network."""
    rows = metadata.set_index('riverId').reindex(river_ids)
    factors = []
    for name in names:
        if name == 'region':
            levels = tuple(sorted(metadata['TDXHydroRegion'].astype(str).unique()))
            codes = pd.Index(levels).get_indexer(rows['TDXHydroRegion'].astype(str))
            factors.append(CelerityFactor('region', codes, levels))
        elif name == 'region_size':
            regions = tuple(sorted(metadata['TDXHydroRegion'].astype(str).unique()))
            region = pd.Index(regions).get_indexer(rows['TDXHydroRegion'].astype(str))
            splits = size_splits(split_km2)
            size = np.searchsorted(splits, rows['DSContArea'].to_numpy() / 1e6, side='right')
            codes = np.where(region >= 0, (len(splits) + 1) * region + size, -1)
            levels = tuple(f'{r}|{label}' for r in regions for label in size_labels(splits))
            factors.append(CelerityFactor('region_size', codes, levels))
        elif name == 'climate':
            latitude = rows['lat'].abs().to_numpy()
            codes = np.select([latitude < 23.5, latitude < 50], [0, 1], 2)
            factors.append(CelerityFactor('climate', codes, CLIMATE_ZONES))
        elif name == 'lake':
            codes = np.where(np.isin(river_ids, list(lakes)), 0, -1)
            factors.append(CelerityFactor('lake', codes, ('lake',), bounded=False))
        else:
            raise ValueError(f'unknown factor {name}')
    return tuple(factors)

def size_splits(split_km2) -> list[float]:
    """The drainage areas, in km², dividing the sizes of region_size, from one area or a list of them."""
    return sorted(float(area) for area in np.atleast_1d(split_km2))

def size_labels(splits: list[float]) -> list[str]:
    """The name of each size of region_size: smaller and larger for one split, or the range of areas of each."""
    if len(splits) == 1:
        return ['smaller', 'larger']
    edges = [f'{area:g}' for area in splits]
    return [f'below{edges[0]}'] + [f'{a}to{b}' for a, b in zip(edges, edges[1:], strict=False)] + [f'above{edges[-1]}']

def starting_theta(args, parameterization: PiecewiseParameterization) -> np.ndarray:
    """The baseline, every river at 0.5 m/s, or the curve of an earlier piecewise fit read at these knots."""
    theta = parameterization.default_theta(0.5)
    if not args.start_from:
        return theta
    best = json.loads((args.start_from.expanduser() / 'best.json').read_text())
    if best.get('kind') != 'piecewise':
        raise ValueError(f'{args.start_from} is not a piecewise fit')
    knots = np.log10(best['knots_km2'])
    values = [best['theta'][f'celerity_{knot:g}km2'] for knot in best['knots_km2']]
    n = len(args.knots)
    theta[:n] = np.interp(np.log10(args.knots), knots, values)
    for i, name in enumerate(parameterization.names[n:], start=n):
        if name in best['theta']:
            theta[i] = best['theta'][name]
        elif name.startswith('region_size['):
            # a new size of a region starts at the geometric mean of the region's sizes of the earlier fit, or at its
            # one multiplier when the earlier fit had one per region
            region = name[len('region_size[') :].split('|')[0]
            earlier = [v for k, v in best['theta'].items() if k.startswith(f'region_size[{region}|')]
            theta[i] = (
                float(np.exp(np.mean(np.log(earlier)))) if earlier else best['theta'].get(f'region[{region}]', 1.0)
            )
        else:
            theta[i] = 1.0
    return np.clip(theta, None, None)

def pick(losses: np.ndarray, candidates: np.ndarray, current: float, tolerance: float) -> int:
    """The candidate of the lowest loss, or the current value unless another lowers the loss by more than tolerance,
    so a value the gauges cannot see stays where it is."""
    keep = int(np.flatnonzero(candidates == current)[0])
    best = int(np.nanargmin(losses))
    return best if losses[best] < losses[keep] - tolerance else keep


# ----------------------------------------------------------------------------------------------------
# from validate_era5.py
# ----------------------------------------------------------------------------------------------------
def read_block(database: str, gids: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """(days, gids) the daily mean discharge of some gauges, NaN without data, read in a process of its own."""
    return daily_means(database, gids, days)

def read_period_gauges(args: argparse.Namespace, river_ids: np.ndarray) -> Observations:
    """Every assigned gauge with discharge on a river of the network and at least --min-days observed days from
    --score-start up to --end, read --jobs processes at a time."""
    days = pd.date_range(args.score_start, args.end, freq='D', inclusive='left')
    first, stop = int(days[0].timestamp()), int((days[-1] + pd.Timedelta(days=1)).timestamp())
    database = str(args.gauges)
    locations = query(
        database,
        """
        select l.gid, l.final_river_id as riverId, p.provider, l.gauge_id, l.station_name, l.river_name,
            l.latitude, l.longitude, l.provider_area_km2
        from locations l join providers p using (provider_id)
        where l.river_status = 'assigned' and l.n_discharge > 0 and l.first_time < ? and l.last_time >= ?
        order by l.gid
        """,
        (stop, first),
    )
    excluded = locations['provider'].map(lambda provider: any(part in provider for part in args.exclude_providers))
    if excluded.any():
        logger.info(f'{int(excluded.sum())} gauges of providers named with {", ".join(args.exclude_providers)} skipped')
        locations = locations[~excluded].reset_index(drop=True)
    in_network = locations['riverId'].isin(river_ids)
    logger.info(
        f'{locations.shape[0]} assigned gauges with discharge overlap {days[0].date()} to {days[-1].date()}; '
        f'{int((~in_network).sum())} are on rivers not in the network and are skipped'
    )
    locations = locations[in_network].reset_index(drop=True)
    blocks = np.array_split(locations['gid'].to_numpy(), max(1, locations.shape[0] // 100))
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = list(pool.map(read_block, [database] * len(blocks), blocks, [days] * len(blocks)))
    observed = np.concatenate(parts, axis=1)
    kept = np.count_nonzero(np.isfinite(observed), axis=0) >= args.min_days
    locations = locations[kept].reset_index(drop=True)
    return Observations(locations, pd.DataFrame(observed[:, kept], index=days, columns=locations['gid'].to_numpy()))

def write_group(routing: Path, group_dir: Path, rivers: np.ndarray) -> None:
    """The network and grid weights of one group's watersheds, written to partial names and then moved into place."""
    network, weights = group_dir / 'network.parquet', group_dir / 'gridweights.nc'
    partial_network, partial_weights = group_dir / 'network.partial.parquet', group_dir / 'gridweights.partial.nc'
    streams.subset_network_to_rivers(
        rivers,
        reference_network(routing),
        partial_network,
        global_weights(routing),
        partial_weights,
    )
    os.replace(partial_weights, weights)
    os.replace(partial_network, network)  # last, so a group with a network file is complete
    return

def scores(observed: np.ndarray, simulated: np.ndarray, min_days: int) -> dict[str, np.ndarray]:
    """
    Every metric of each row of simulated against observed, (gauges, days) each, over the days both are finite; NaN
    for a gauge with fewer than min_days such days. All follow from the paired means, standard deviations (over n),
    and correlation: MSE = (mean_s - mean_o)² + std_s² + std_o² - 2 r std_s std_o, and NSE = 1 - MSE / std_o².
    """
    mean_o, mean_s, std_o, std_s, r, n = np.moveaxis(metrics.paired_moments(observed, simulated, min_days), -1, 0)
    enough = n >= min_days
    with np.errstate(divide='ignore', invalid='ignore'):
        defined = enough & (std_o > 0) & (std_s > 0) & (mean_o != 0) & (mean_s != 0)
        beta = np.where(defined, mean_s / mean_o, np.nan)
        gamma = np.where(defined, (std_s / mean_s) / (std_o / mean_o), np.nan)
        kge = 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)
        covariance = np.where(std_s > 0, r * std_s * std_o, 0.0)  # a constant simulation has no covariance, r or not
        mse = np.where(enough, (mean_s - mean_o) ** 2 + std_s**2 + std_o**2 - 2 * covariance, np.nan)
        mse = np.maximum(mse, 0.0)  # rounding can leave a perfect simulation a hair below zero
        nse = np.where(enough & (std_o > 0), 1 - mse / std_o**2, np.nan)
    r = np.where(enough, r, np.nan)
    return {
        'days': np.where(np.isfinite(n), n, 0).astype(np.int64),
        'mean_observed': np.where(enough, mean_o, np.nan),
        'mean_simulated': np.where(enough, mean_s, np.nan),
        'kge': kge,
        'r': r,
        'beta': beta,
        'gamma': gamma,
        'nse': nse,
        'me': np.where(enough, mean_s - mean_o, np.nan),
        'mse': mse,
        'rmse': np.sqrt(mse),
        'r2': r**2,
    }


# ----------------------------------------------------------------------------------------------------
# from compare_kge.py
# ----------------------------------------------------------------------------------------------------
SUMMARY_AREA_BINS_KM2 = (0, 100, 1e3, 1e4, 1e5, np.inf)

PARTS = ('kge', 'r', 'beta', 'gamma')

def summary(table: pd.DataFrame, window: str, sets: list[str]) -> str:
    """The median KGE and its parts of each set over the gauges scored in a window, and by drainage area, as text."""
    before, after = sets
    scored = table[table[f'{window}_days'] > 0].dropna(subset=[f'{window}_{name}_kge' for name in sets])
    kge_before, kge_after = scored[f'{window}_{before}_kge'], scored[f'{window}_{after}_kge']
    lines = [
        f'{window}: {scored.shape[0]} gauges scored',
        f'  {"":>22}  {before:>10}  {after:>10}',
        *(
            f'  {"median " + part:>22}  {scored[f"{window}_{before}_{part}"].median():>10.3f}  '
            f'{scored[f"{window}_{after}_{part}"].median():>10.3f}'
            for part in PARTS
        ),
        f'  {"mean kge":>22}  {kge_before.mean():>10.3f}  {kge_after.mean():>10.3f}',
        f'  {"share kge > -0.41":>22}  {(kge_before > -0.41).mean():>10.3f}  {(kge_after > -0.41).mean():>10.3f}',
        f'  {"share kge > 0":>22}  {(kge_before > 0).mean():>10.3f}  {(kge_after > 0).mean():>10.3f}',
        f'  share of gauges whose kge improved: {(kge_after > kge_before).mean():.3f}, '
        f'median change {(kge_after - kge_before).median():+.4f}',
        f'  {"area km2":>22}  {"gauges":>6}  {"median kge " + before:>18}  {"median kge " + after:>18}  '
        f'{"improved":>8}',
    ]
    bands = pd.cut(scored['area_km2'], SUMMARY_AREA_BINS_KM2)
    for band in bands.cat.categories:
        in_band = bands == band
        lines.append(
            f'  {str(band):>22}  {int(in_band.sum()):>6}  {kge_before[in_band].median():>18.3f}  '
            f'{kge_after[in_band].median():>18.3f}  {(kge_after[in_band] > kge_before[in_band]).mean():>8.3f}'
        )
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------------
# from calibrate_watersheds.py
# ----------------------------------------------------------------------------------------------------
def base_celerity(args, network, metadata, lakes, start_from: Path | None) -> np.ndarray:
    """(n,) the celerity of each river of the network: the global equations of --base, replaced by the celerity of the
    earlier fit start_from on every river that fit has."""
    best = json.loads((args.base / 'best.json').read_text())
    if best.get('kind') != 'piecewise':
        raise ValueError(f'{args.base} is not a piecewise fit of calibrate_k_search.py')
    if best['fixed_x'] != args.fixed_x:
        raise ValueError(f'--base has x {best["fixed_x"]}, and this run --fixed-x {args.fixed_x}')
    parameterization = PiecewiseParameterization.from_table(
        metadata,
        network.river_ids,
        knots_km2=tuple(best['knots_km2']),
        celerity_bounds=tuple(best['celerity_bounds']),
        fixed_x=best['fixed_x'],
        factors=factors_for(best.get('factors', []), network.river_ids, metadata, lakes, best.get('split_km2', 1e4)),
    )
    celerity = parameterization.celerity([best['theta'][name] for name in parameterization.names])
    if start_from:
        earlier = pd.read_parquet(start_from / 'celerity.parquet', columns=['riverId', 'celerity', 'x'])
        if not np.allclose(earlier['x'], args.fixed_x):
            raise ValueError(f'{start_from} was fitted with another x than --fixed-x {args.fixed_x}')
        earlier = earlier.set_index('riverId')['celerity'].reindex(network.river_ids).to_numpy()
        logger.info(f'{np.isfinite(earlier).sum()} rivers start from {start_from}, the rest from --base')
        celerity = np.where(np.isfinite(earlier), earlier, celerity)
    return celerity


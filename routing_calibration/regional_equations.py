"""
Fit the regional equations of celerity, the baseline routing every river gets: celerity piecewise linear in log10
drainage area between the --knots, times a multiplier of each TDX-Hydro region and size (divided at --split-km2) and one
of lakes (--factors), within --celerity-min to --celerity-max m/s, with x fixed at --fixed-x. k is a river's Length over
its celerity. baseline_routing.py turns the fit into every river's k and x.

The equations are scored at the gauges of every region over a period of that region's own: the years in which the
region has the most gauges, so the fit and its test see as many gauges as the gauge database holds. TDX-Hydro regions
are separate basins, so each region can be routed over different years. For every region, the --block-years years
starting at one of the years from --first-start every --start-step years with the most gauges of at least --min-days
observed days is its fit period, and the block that does not overlap it with the most gauges is its held-out period
(the pair with the most gauges in all). The regions that share a period are routed together, from one spin-up year
before it. One set of equations is scored by the mean absolute lag of the best cross-correlation over the informative
gauges of every period at once, and fitted by coordinate descent: each knot, then each multiplier, is tried at a grid
of values routed together, and the best kept. The fit is then scored on the held-out periods by timing and by the KGE
(2012), its parts, NSE, and r, against the reference network (0.5 m/s) and the fits of --compare.

This is calibrate_k_search_periods.py of the calibration phases; phase 4 fit the equations RFS v3 uses with it, from
the phase 1 fit (P13) given as --start-from:

    python routing_calibration/regional_equations.py \\
        --hydrography $HYDROGRAPHY --routing $ROUTING --forcings $ERA5 --gauges $GAUGE_DB --exclude-providers CARAVAN \\
        --inputs $CALIBRATION/routing/equations-inputs_10yr-periods_no-caravan \\
        --run $CALIBRATION/routing/equations_10yr-periods_6knots_0.05-2.5_region-size-split1000-lake \\
        --start-from config/routing_equations.json

A run that stopped is continued by running the same command again: the search resumes after the last step it wrote to
progress.json. --inputs holds the year counts of every gauge, the plan of periods (plan.json), and the gauges, network,
and grid weights of each group of regions sharing a period (fit_<years>/ and heldout_<years>/), written the first time
and read after that; plan_basins.py reads its year counts too. --run is the folder of this fit, named for what it is,
and holds best.json, the fitted equations; copied to config/routing_equations.json, they become the baseline every
calibration starts from.
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import river_route as rr
from river_route.calibration import Calibrater, HeldRunoff, Observations, PiecewiseParameterization

from rfs_calibration.routing.common import (
    factors_for,
    informative,
    pick,
    read_metadata,
    reference_network,
    size_splits,
    starting_theta,
    timing_by_area,
    write_group,
)
from rfs_calibration.routing.common import read_period_gauges as read_gauges
from rfs_calibration.routing.common import scores as skill_scores
from rfs_calibration.routing.gauge_db import query

logger = logging.getLogger('regional_equations')

SKILL = ('kge', 'r', 'beta', 'gamma', 'nse')


# ------------------------------------------------------------------------------------------------------ the periods
def count_days(database: str, gids: np.ndarray) -> pd.DataFrame:
    """The days observed in each year at some gauges, read in a process of its own."""
    gids = ', '.join(str(int(gid)) for gid in gids)  # written into the query, which DuckDB reads fastest
    if Path(database).suffix == '.duckdb':
        year = 'year(epoch_ms(time * 1000))'  # a UTC timestamp; to_timestamp would be local time
        day = 'time // 86400'
    else:
        year = "cast(strftime('%Y', time, 'unixepoch') as integer)"
        day = 'time / 86400'
    return query(
        database,
        f'select gid, {year} as year, count(distinct {day}) as days from measurements '
        f'where gid in ({gids}) and discharge is not null group by gid, year',
    )


def gauge_years(args: argparse.Namespace, metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The days observed in each year at every assigned gauge on a river of the network, and the region of each."""
    years_file, locations_file = args.inputs / 'gauge_years.parquet', args.inputs / 'gauge_locations.parquet'
    if not years_file.exists():
        logger.info('Counting the days observed in each year at every gauge')
        locations = query(
            args.gauges,
            'select l.gid, l.final_river_id as riverId, p.provider from locations l join providers p '
            "using (provider_id) where l.river_status = 'assigned' and l.n_discharge > 0",
        )
        excluded = locations['provider'].map(lambda provider: any(part in provider for part in args.exclude_providers))
        network_ids = pd.read_parquet(reference_network(args.routing), columns=['riverId'])['riverId']
        locations = locations[~excluded & locations['riverId'].isin(network_ids)].reset_index(drop=True)
        rivers = metadata.set_index('riverId').reindex(locations['riverId'])
        locations['region'] = rivers['TDXHydroRegion'].astype(str).to_numpy()
        blocks = np.array_split(locations['gid'].to_numpy(), max(1, locations.shape[0] // 100))
        with ProcessPoolExecutor(args.jobs) as pool:
            years = pd.concat(pool.map(count_days, [str(args.gauges)] * len(blocks), blocks), ignore_index=True)
        locations.to_parquet(locations_file, index=False)
        partial = years_file.with_suffix('.partial.parquet')
        years.to_parquet(partial, index=False)
        os.replace(partial, years_file)
    return pd.read_parquet(years_file), pd.read_parquet(locations_file)


def plan_periods(args: argparse.Namespace, metadata: pd.DataFrame) -> dict:
    """Each region's fit and held-out block, and the regions of each group sharing a block, written to plan.json."""
    plan_file = args.inputs / 'plan.json'
    if plan_file.exists():
        return json.loads(plan_file.read_text())
    years, locations = gauge_years(args, metadata)
    first, last = args.first_start - 1, args.last_year + 1
    table = years[(years['year'] >= first) & (years['year'] < last)]
    days = table.pivot_table(index='gid', columns='year', values='days', fill_value=0)
    days = days.reindex(index=locations['gid'], columns=range(first, last), fill_value=0).to_numpy()
    cumulative = np.concatenate((np.zeros((days.shape[0], 1)), days.cumsum(axis=1)), axis=1)
    L = args.block_years
    starts = [s for s in range(args.first_start, args.last_year + 2 - L, args.start_step)]

    def gauges_in(rows: np.ndarray, start: int) -> int:
        return int(((cumulative[rows, start - first + L] - cumulative[rows, start - first]) >= args.min_days).sum())

    regions, groups = {}, {}
    for region, rows in locations.groupby('region').indices.items():
        count = {s: gauges_in(rows, s) for s in starts}
        pairs = [(f, h) for f in starts for h in starts if abs(f - h) >= L]
        fit, heldout = max(pairs, key=lambda p: (count[p[0]] + count[p[1]], min(count[p[0]], count[p[1]]), p))
        if count[fit] == 0:
            continue
        regions[region] = {
            'fit': f'fit_{fit}-{fit + L - 1}',
            'heldout': f'heldout_{heldout}-{heldout + L - 1}',
            'fit_gauges': count[fit],
            'heldout_gauges': count[heldout],
        }
        for role, start in (('fit', fit), ('heldout', heldout)):
            group = groups.setdefault(
                f'{role}_{start}-{start + L - 1}',
                {
                    'role': role,
                    'start': f'{start - 1}-01-01',
                    'score_start': f'{start}-01-01',
                    'end': f'{start + L}-01-01',
                    'regions': [],
                },
            )
            group['regions'].append(region)
    plan = {'block_years': L, 'min_days': args.min_days, 'regions': regions, 'groups': dict(sorted(groups.items()))}
    partial = plan_file.with_suffix('.partial.json')
    partial.write_text(json.dumps(plan, indent=2))
    os.replace(partial, plan_file)
    return plan


def prepare(args: argparse.Namespace, metadata: pd.DataFrame) -> dict:
    """The plan, and each group's gauges, network, and grid weights, unless already written."""
    args.inputs.mkdir(parents=True, exist_ok=True)
    plan = plan_periods(args, metadata)
    region_of = metadata.set_index('riverId')['TDXHydroRegion'].astype(str)
    for name, group in plan['groups'].items():
        gauges_dir = args.inputs / name / 'gauges'
        if (gauges_dir / 'observed.parquet').exists():
            continue
        logger.info(f'Reading the gauges of {name}, {len(group["regions"])} regions')
        period = argparse.Namespace(**{**vars(args), 'score_start': group['score_start'], 'end': group['end']})
        river_ids = region_of.index[region_of.isin(group['regions'])].to_numpy()
        read_gauges(period, river_ids).to_parquet(gauges_dir)
    missing = [args.inputs / name for name in plan['groups'] if not (args.inputs / name / 'network.parquet').exists()]
    if missing:
        logger.info(f'Cutting the network and grid weights of {len(missing)} groups')
        rivers = [Observations.from_parquet(d / 'gauges').river_ids for d in missing]
        with ProcessPoolExecutor(min(args.jobs, len(missing))) as pool:
            list(pool.map(write_group, [args.routing] * len(missing), missing, rivers))
    for name, group in plan['groups'].items():
        group['gauges'] = int(pd.read_parquet(args.inputs / name / 'gauges' / 'locations.parquet').shape[0])
        logger.info(
            f'  {name}: {group["gauges"]} gauges in {len(group["regions"])} regions, routed from {group["start"]}'
        )
    return plan


# ------------------------------------------------------------------------------------------------------ the problem
class PeriodProblems:
    """
    The Calibraters of several groups of regions, each over its own period, scored as one: every set is routed
    in every group, and the lag and correlation of the gauges of all the groups are joined, in the order of the groups,
    into one loss.
    """

    def __init__(self, args, plan: dict, role: str, metadata: pd.DataFrame, lakes: set[int]) -> None:
        self.names = [name for name, group in plan['groups'].items() if group['role'] == role]
        self.problems, self.parameterizations, self.gauges = [], [], []
        groups = [plan['groups'][name] for name in self.names]

        def load(name: str, group: dict):
            directory = args.inputs / name
            network = rr.Network(directory / 'network.parquet')
            grid = rr.GridRunoff(directory / 'gridweights.nc', var_x='longitude', var_y='latitude', var_t='valid_time')
            years = range(pd.Timestamp(group['start']).year, pd.Timestamp(group['end']).year)
            stores = [args.forcings / f'{year}.zarr' for year in years]
            missing = [store for store in stores if not store.exists()]
            if missing:
                raise FileNotFoundError(f'no runoff at {", ".join(map(str, missing))}')
            runoff = HeldRunoff.from_grid(grid, stores, group['start'], group['end'])
            return network, Observations.from_parquet(directory / 'gauges'), runoff

        started = time.perf_counter()
        with ThreadPoolExecutor(args.load_threads) as pool:
            loaded = list(pool.map(load, self.names, groups))
        logger.info(f'Read the runoff of {len(self.names)} {role} groups in {time.perf_counter() - started:.0f} s')
        for (network, gauges, runoff), group in zip(loaded, groups, strict=True):
            parameterization = parameterization_for(args, network, metadata, lakes)
            self.parameterizations.append(parameterization)
            self.gauges.append(gauges)
            self.problems.append(
                Calibrater(
                    network,
                    parameterization,
                    gauges,
                    runoff,
                    score_start=group['score_start'],
                    concurrent=args.concurrent,
                    threads=args.threads,
                    max_lag_days=args.max_lag_days,
                    min_days=args.min_days,
                    shape_weight=0.0,
                )
            )
        self.parameterization = self.parameterizations[0]  # names, factors, and levels are the same in every group
        self.group = np.concatenate([np.full(p.observation_rows.shape[0], i) for i, p in enumerate(self.problems)])
        self.area_km2 = np.concatenate(
            [pz.area[p.observation_rows] / 1e6 for pz, p in zip(self.parameterizations, self.problems, strict=True)]
        )
        self.weights = np.ones(self.area_km2.shape[0])
        self.n_rivers = sum(p.network.size for p in self.problems)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        for problem in self.problems:
            problem.close()

    @property
    def locations(self) -> pd.DataFrame:
        """A row per gauge of every group, in the order of the lags, with its group's name."""
        return pd.concat(
            [g.locations.assign(group=name) for g, name in zip(self.gauges, self.names, strict=True)], ignore_index=True
        )

    def codes(self, factor_name: str) -> np.ndarray:
        """(gauges,) the level of a factor of the river of each gauge of every group."""
        return np.concatenate(
            [
                next(f for f in pz.factors if f.name == factor_name).codes[p.observation_rows]
                for pz, p in zip(self.parameterizations, self.problems, strict=True)
            ]
        )

    def set_observation_weights(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)

    def loss(self, lag: np.ndarray, correlation: np.ndarray) -> np.ndarray:
        """(sets,) the weighted mean absolute lag over the gauges of every group, as Calibrater.loss."""
        scored = np.isfinite(lag) & np.isfinite(correlation)
        weights = np.where(scored, self.weights, 0)
        total = weights.sum(axis=-1)
        weighted = (weights * np.where(scored, np.abs(lag), 0)).sum(axis=-1)
        return np.divide(weighted, total, out=np.full(total.shape, np.nan), where=total > 0)

    def evaluate(self, thetas: np.ndarray, skill: bool = False):
        """The loss, lag, and correlation of every set at every gauge of every group, and with skill the KGE, its
        parts, and NSE of each, (sets, len(SKILL), gauges)."""
        thetas = np.atleast_2d(thetas)
        lags, correlations, skills = [], [], []
        for problem in self.problems:
            evaluation = problem.evaluate(thetas)
            lags.append(evaluation.lag)
            correlations.append(evaluation.correlation)
            if skill:
                routed = evaluation.simulated[..., problem.scored]
                skills.append(
                    np.stack(
                        [
                            np.stack([skill_scores(problem.observed, s, problem.min_days)[m] for m in SKILL])
                            for s in routed
                        ]
                    )
                )
            del evaluation
        lag, correlation = np.concatenate(lags, axis=-1), np.concatenate(correlations, axis=-1)
        return self.loss(lag, correlation), lag, correlation, (np.concatenate(skills, axis=-1) if skill else None)


def parameterization_for(args, network, metadata, lakes) -> PiecewiseParameterization:
    return PiecewiseParameterization.from_table(
        metadata,
        network.river_ids,
        knots_km2=tuple(args.knots),
        celerity_bounds=(args.celerity_min, args.celerity_max),
        fixed_x=args.fixed_x,
        factors=factors_for(args.factors, network.river_ids, metadata, lakes, args.split_km2),
    )


def evaluate_losses(problems: PeriodProblems, thetas: np.ndarray, batch: int):
    """The loss and lag of every set, routed batch sets at a time."""
    losses, lags = [], []
    for i in range(0, len(thetas), batch):
        loss, lag, _, _ = problems.evaluate(thetas[i : i + batch])
        losses.append(loss)
        lags.append(lag)
    return np.concatenate(losses), np.concatenate(lags)


def theta_of(fit: Path, parameterization: PiecewiseParameterization) -> np.ndarray:
    """The coefficients of an earlier fit of the same knots and factors."""
    best = json.loads(fit.read_text())
    missing = [name for name in parameterization.names if name not in best['theta']]
    if missing or best.get('fixed_x') != parameterization.fixed_x:
        raise ValueError(f'{fit} is not a fit of these knots, factors, and x ({len(missing)} coefficients missing)')
    return np.array([best['theta'][name] for name in parameterization.names])


# ----------------------------------------------------------------------------------------------------- the search
def search(args, problems: PeriodProblems, theta: np.ndarray, history: list) -> tuple[np.ndarray, float]:
    """The coordinate descent of calibrate_k_search.py over the gauges of every period at once. After every step the
    coefficients and history are written to progress.json, and a run continued from it skips the steps it finished."""
    progress_file = args.run / 'progress.json'
    done = 0
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        done, theta = progress['steps'], np.array(progress['theta'])
        history.extend(progress['history'])
        logger.info(f'Continuing after the {done} steps of {progress_file}')
    step = 0

    def finished() -> bool:
        """Whether the step about to start was finished by an earlier run; otherwise counts it as the next."""
        nonlocal step
        step += 1
        return step <= done

    def checkpoint() -> None:
        partial = progress_file.with_suffix('.partial.json')
        partial.write_text(json.dumps({'steps': step, 'theta': theta.tolist(), 'history': history}))
        os.replace(partial, progress_file)

    parameterization = problems.parameterization
    n_knots = len(args.knots)
    knot_grid = np.geomspace(args.celerity_min, args.celerity_max, args.grid_size)
    scale_grid = np.geomspace(1 / args.factor_range, args.factor_range, args.factor_grid_size)
    lake_grid = np.geomspace(args.lake_min, 1.0, args.factor_grid_size)
    batch = 2 * args.concurrent

    def record(name: str, value: str, new_loss: float, started: float) -> None:
        history.append({'step': name, 'value': value, 'loss': new_loss})
        logger.info(f'  {name}: {value}, loss {new_loss:.4f} ({time.perf_counter() - started:.0f} s)')
        checkpoint()

    loss = float(problems.evaluate(theta)[0][0])
    for sweep in range(1, args.sweeps + 1):
        logger.info(f'Sweep {sweep}')
        for j in range(n_knots):
            if finished():
                continue
            started = time.perf_counter()
            candidates = np.unique(np.append(knot_grid, theta[j]))
            thetas = np.repeat(theta[None], len(candidates), axis=0)
            thetas[:, j] = candidates
            losses, _ = evaluate_losses(problems, thetas, batch)
            best = pick(losses, candidates, theta[j], args.tolerance)
            theta, loss = thetas[best], float(losses[best])
            record(parameterization.names[j], f'{theta[j]:.3f} m/s', loss, started)
        for factor in parameterization.factors:
            started = time.perf_counter()
            where = parameterization.factor_slices()[factor.name]
            if factor.name in ('region', 'region_size'):
                if finished():
                    continue
                # each region's multipliers at its own gauges, the smaller rivers of every region first
                candidates = np.unique(np.append(scale_grid, 1.0))
                gauge_level = problems.codes(factor.name)
                n_sizes = len(size_splits(args.split_km2)) + 1 if factor.name == 'region_size' else 1
                for size in range(n_sizes):
                    levels = [lv for lv in range(len(factor.levels)) if lv % n_sizes == size]
                    columns = where.start + np.asarray(levels)
                    thetas = np.repeat(theta[None], len(candidates), axis=0)
                    thetas[:, columns] *= candidates[:, None]
                    _, lags = evaluate_losses(problems, thetas, batch)
                    errors = np.abs(lags)
                    for level in levels:
                        at = (problems.weights > 0) & (gauge_level == level)
                        if at.sum() < args.min_region_gauges:
                            continue
                        level_loss = np.nanmean(errors[:, at], axis=1)
                        theta[where.start + level] *= candidates[pick(level_loss, candidates, 1.0, args.tolerance)]
                loss = float(problems.evaluate(theta)[0][0])
                fitted = theta[where][theta[where] != 1]
                record(
                    factor.name,
                    f'{fitted.size} multipliers refitted, from {fitted.min(initial=1):.2f} to '
                    f'{fitted.max(initial=1):.2f}',
                    loss,
                    started,
                )
                continue
            for level in range(len(factor.levels)):
                if finished():
                    continue
                i = where.start + level
                grid = lake_grid if factor.name == 'lake' else theta[i] * scale_grid
                candidates = np.unique(np.append(grid, theta[i]))
                thetas = np.repeat(theta[None], len(candidates), axis=0)
                thetas[:, i] = candidates
                losses, _ = evaluate_losses(problems, thetas, batch)
                best = pick(losses, candidates, theta[i], args.tolerance)
                theta, loss = thetas[best], float(losses[best])
                record(parameterization.names[i], f'{theta[i]:.3f}', loss, started)
        logger.info(f'After sweep {sweep}, loss {loss:.4f}:\n{parameterization.describe(theta)}')
    return theta, loss


def skill_summary(locations: pd.DataFrame, skill: np.ndarray, sets: list[str], min_days_scored: np.ndarray) -> str:
    """The median KGE and its parts and NSE of each set over the gauges every set scores, by drainage area."""
    kge = skill[:, 0]
    scored = np.all(np.isfinite(kge), axis=0) & min_days_scored
    lines = [f'  {scored.sum()} gauges scored by KGE', f'  {"median":>22}' + ''.join(f'  {s[-14:]:>14}' for s in sets)]
    for m, name in enumerate(SKILL):
        lines.append(f'  {name:>22}' + ''.join(f'  {np.median(skill[i, m, scored]):>14.3f}' for i in range(len(sets))))
    lines.append(
        f'  {"share kge > 0":>22}' + ''.join(f'  {(kge[i, scored] > 0).mean():>14.3f}' for i in range(len(sets)))
    )
    for i in range(1, len(sets)):
        lines.append(f'  {sets[i]}: kge better than {sets[0]} at {(kge[i, scored] > kge[0, scored]).mean():.1%}')
    bands = pd.cut(locations['area_km2'], (0, 100, 1e3, 1e4, 1e5, np.inf))
    lines.append(f'  {"area km2, median kge":>22}  {"gauges":>6}' + ''.join(f'  {s[-14:]:>14}' for s in sets))
    for band in bands.cat.categories:
        at = scored & (bands == band).to_numpy()
        lines.append(
            f'  {str(band):>22}  {int(at.sum()):>6}'
            + ''.join(f'  {np.median(kge[i, at]) if at.any() else np.nan:>14.3f}' for i in range(len(sets)))
        )
    return '\n'.join(lines)


def main(args: argparse.Namespace) -> None:
    for name in ('inputs', 'run', 'hydrography', 'routing', 'gauges', 'forcings'):
        setattr(args, name, getattr(args, name).expanduser())
    args.start_from = args.start_from.expanduser() if args.start_from else None
    args.compare = [fit.expanduser() for fit in args.compare or []]
    arguments = {k: str(v) for k, v in vars(args).items()}
    if (args.run / 'summary.txt').exists():
        logger.info(f'{args.run} is a finished run; name a new folder to run again')
        return
    if args.run.exists():
        before = json.loads((args.run / 'arguments.json').read_text()) if (args.run / 'arguments.json').exists() else {}
        changed = sorted(k for k in set(before) | set(arguments) if before.get(k) != arguments.get(k))
        if changed:
            raise FileExistsError(f'{args.run} holds a run with other {", ".join(changed)}; name a new folder')
        logger.info(f'Continuing the unfinished run in {args.run}')
    metadata, lakes = read_metadata(args.hydrography)
    started_all = time.perf_counter()
    plan = prepare(args, metadata)
    args.run.mkdir(parents=True, exist_ok=True)
    (args.run / 'arguments.json').write_text(json.dumps(arguments, indent=2))
    logger.info(f'Writing this run to {args.run}')
    history = []

    with PeriodProblems(args, plan, 'fit', metadata, lakes) as problems:
        parameterization = problems.parameterization
        baseline_theta = parameterization.default_theta(0.5)
        theta = starting_theta(args, parameterization)
        _, lag, correlation, _ = problems.evaluate(np.vstack((baseline_theta, theta)))
        scored = informative(lag[0], correlation[0], args) & (problems.area_km2 >= args.min_area_km2)
        problems.set_observation_weights(scored.astype(np.float64))
        baseline_loss, start_loss = problems.loss(lag, correlation)
        logger.info(
            f'{problems.n_rivers} rivers in {len(problems.names)} fit groups, {int(scored.sum())} of '
            f'{scored.shape[0]} gauges scored, baseline loss {baseline_loss:.4f}, starting loss {start_loss:.4f}, '
            f'theta of {parameterization.size}'
        )
        theta, loss = search(args, problems, theta, history)
        _, final_lag, _, _ = problems.evaluate(theta)
        fit_lags = {'baseline': lag[0], 'start': lag[1], 'fit': final_lag[0]}
        logger.info(f'Fit periods, in days, late when positive:\n{timing_by_area(problems.area_km2, scored, fit_lags)}')
        problems.locations.assign(
            area_km2=problems.area_km2, scored=scored, **{f'{k}_lag': v for k, v in fit_lags.items()}
        ).to_parquet(args.run / 'gauge_scores.parquet', index=False)
    pd.DataFrame(history).to_csv(args.run / 'history.csv', index=False)
    best_json = {
        'kind': 'piecewise',
        'knots_km2': list(args.knots),
        'theta': dict(zip(parameterization.names, map(float, theta), strict=True)),
        'celerity_bounds': [args.celerity_min, args.celerity_max],
        'fixed_x': args.fixed_x,
        'factors': list(args.factors),
        'split_km2': size_splits(args.split_km2),
        'loss': loss,
        'baseline_loss': float(baseline_loss),
        'start_loss': float(start_loss),
        'shape_weight': 0.0,
        'gauges_scored': int(scored.sum()),
        'periods': {region: entry['fit'] for region, entry in plan['regions'].items()},
        'stages': [],
    }
    (args.run / 'best.json').write_text(json.dumps(best_json, indent=2))

    # the fit on the held-out periods, against the baseline and the fits of --compare
    sets = ['baseline'] + [fit.stem for fit in args.compare] + [args.run.name]
    with PeriodProblems(args, plan, 'heldout', metadata, lakes) as problems:
        thetas = np.vstack(
            [problems.parameterization.default_theta(0.5)]
            + [theta_of(fit, problems.parameterization) for fit in args.compare]
            + [theta]
        )
        _, lag, correlation, skill = problems.evaluate(thetas, skill=True)
        scored = informative(lag[0], correlation[0], args) & (problems.area_km2 >= args.min_area_km2)
        locations = problems.locations.assign(area_km2=problems.area_km2, scored=scored)
        lags = dict(zip(sets, lag, strict=True))
        table = locations.assign(**{f'{s}_lag': v for s, v in lags.items()})
        for i, name in enumerate(sets):
            table = table.assign(**{f'{name}_{m}': skill[i, j] for j, m in enumerate(SKILL)})
        table.to_parquet(args.run / 'gauge_scores_validation.parquet', index=False)
        mean_lag = {name: float(np.nanmean(np.abs(v[scored]))) for name, v in lags.items()}
        text = (
            f'Held-out periods ({", ".join(problems.names)}), {problems.n_rivers} rivers\n'
            f'Mean |lag| in days over {int(scored.sum())} informative gauges (>= {args.min_area_km2:g} km2):\n'
            + '\n'.join(f'  {name:<90} {value:.4f}' for name, value in mean_lag.items())
            + f'\n{timing_by_area(problems.area_km2, scored, lags)}\n\nSkill, every gauge of the held-out periods:\n'
            + skill_summary(locations, skill, sets, np.ones(scored.shape[0], dtype=bool))
            + f'\n\nThe fit:\n{parameterization.describe(theta)}\n'
        )
    (args.run / 'validation.json').write_text(json.dumps({'mean_abs_lag_days': mean_lag}, indent=2))
    (args.run / 'summary.txt').write_text(text)
    logger.info(f'\n{text}\nIn all {time.perf_counter() - started_all:.0f} s')
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, required=True, help='folder of the plan and the groups of regions')
    parser.add_argument('--run', type=Path, required=True, help='folder of this fit, which must not exist yet')
    parser.add_argument('--gauges', type=Path, required=True, help='gauge database')
    parser.add_argument('--exclude-providers', nargs='*', default=[], help='skip providers whose name contains these')
    parser.add_argument('--hydrography', type=Path, required=True, help='the published v3 hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True,
                        help='the routing folder of inputs/: the reference network and the ERA5 grid weights')
    parser.add_argument('--forcings', type=Path, required=True, help='folder of yearly ERA5 runoff stores, <year>.zarr')
    parser.add_argument('--block-years', type=int, default=10, help='years of each fit and held-out period')
    parser.add_argument('--first-start', type=int, default=1945, help='the earliest first year of a period')
    parser.add_argument('--start-step', type=int, default=5, help='years between the first years of the periods')
    parser.add_argument('--last-year', type=int, default=2024, help='the latest year a period may include')
    parser.add_argument('--start-from', type=Path, help='an earlier piecewise fit, its json, to start the search from')
    parser.add_argument(
        '--compare', type=Path, nargs='*', help='the json of earlier fits of these knots to score on held-out years'
    )
    parser.add_argument('--knots', type=float, nargs='+', default=[10, 100, 1e3, 1e4, 1e5, 1e6], help='km2')
    parser.add_argument('--factors', nargs='*', default=['region_size', 'lake'], help='multipliers of the celerity: region, region_size, lake, climate')
    parser.add_argument('--split-km2', type=float, nargs='+', default=[1000.0], help='areas dividing region sizes')
    parser.add_argument('--celerity-min', type=float, default=0.05, help='m/s')
    parser.add_argument('--celerity-max', type=float, default=2.5, help='m/s')
    parser.add_argument('--fixed-x', type=float, default=0.2, help='Muskingum x of every river')
    parser.add_argument('--sweeps', type=int, default=2, help='sweeps of the coordinate descent')
    parser.add_argument('--grid-size', type=int, default=41, help='celerities tried at each knot')
    parser.add_argument('--factor-range', type=float, default=3.0, help='multipliers tried from 1/range to range')
    parser.add_argument('--factor-grid-size', type=int, default=15, help='multipliers tried')
    parser.add_argument('--lake-min', type=float, default=0.002, help='the smallest lake multiplier tried')
    parser.add_argument('--tolerance', type=float, default=1e-4, help='days a change must lower the loss by')
    parser.add_argument('--min-region-gauges', type=int, default=15, help='fewest gauges a multiplier is fitted at')
    parser.add_argument('--min-area-km2', type=float, default=100, help='smallest drainage area of a scored gauge')
    parser.add_argument('--min-baseline-correlation', type=float, default=0.5, help='of a scored gauge')
    parser.add_argument('--max-lag-days', type=int, default=10, help='largest lag searched')
    parser.add_argument('--min-days', type=int, default=365, help='fewest observed days of a gauge in a period')
    parser.add_argument('--jobs', type=int, default=16, help='processes reading the gauges and cutting the networks')
    parser.add_argument('--load-threads', type=int, default=4, help='groups whose runoff is read at once')
    parser.add_argument('--concurrent', type=int, default=15, help='sets routed at once')
    parser.add_argument('--threads', type=int, default=2, help='threads each set is routed on')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    main(parser.parse_args())

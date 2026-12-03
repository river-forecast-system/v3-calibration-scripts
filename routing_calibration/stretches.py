"""
Calibrate the celerity, and so the k, of the rivers of every gauge's own watershed so the routed discharge fits that
gauge as closely as possible, without the Kling-Gupta efficiency (2012) of any gauge getting worse.

Each gauge owns the stretch of rivers between it and the gauges upstream of it, its inter-gauge area: in DFS order a
river's watershed is the rows from riverIndex - upstreamCount to riverIndex, and each river belongs to the nearest
gauged river at or downstream of it. Rivers upstream of no gauge belong to no stretch and keep their celerity. Each
stretch has one multiplier of the celerity of its rivers, or one for each size of its rivers divided at the areas of
--size-split-km2, which multiplies the starting celerity: the regional equations of --equations, or the
celerity of each river of an earlier fit of this script given by --start-from.

Observations are fitted from upstream down. A gauge's level is 0 when no gauge is upstream of it and otherwise one more than
the highest level upstream of it, so the stretches of one level never drain into each other, each changes only its own
gauge and the gauges downstream of it, and every stretch of a level is fitted at once in the same routing runs: each
set routed multiplies every stretch of the level by the same value of a grid, and each stretch takes the value best at
its own gauge. The grid spans 1/--factor-range to --factor-range in --grid-size steps around each stretch's current
multiplier. A stretch that takes an end of the coarse grid has it again around its new multiplier, up to
--expand-rounds more times, and then --refine-rounds finer grids of --refine-grid-size steps span one step of the grid
before.

KGE is computed over every scored day a gauge has an observation. A stretch moves only to a multiplier at which every
gauge on its river has at least the KGE it had at the start of this run, and the mean KGE of those gauges rises by more
than --tolerance. Observations downstream see the changes of the stretches upstream of them before their own stretch is
fitted. If a gauge's own stretch cannot bring it back to its starting KGE, every stretch of its watershed returns to
its starting celerity, which gives that gauge and every gauge upstream of it exactly their starting discharge, and its
own stretch is fitted again from there. So no gauge ends worse than it started, over the period fitted.

Each run fits one period, a basin's from plan_basins.py: its inputs folder and the years with the most gauges. Fit
longer and longer periods, each starting from the last with --start-from. This is calibrate_watersheds.py of the
calibration phases; phase 4 ran it in five basins on top of its regional equations, with celerity held to 0.2-2.0 m/s:

    python routing_calibration/stretches.py --hydrography $HYDROGRAPHY --routing $ROUTING --forcings $ERA5 \\
        --gauges $GAUGE_DB --equations config/routing_equations.json \\
        --inputs <a basin's inputs, from basins.json> --run <the basin's folder of stretches> \\
        --start <the hour before the basin's period> --score-start <its first day> --end <the day after it>

plan_basins.py writes these commands for every basin, and run_stretches.sh runs them.

--inputs is the folder of the gauges, network subset, and grid weights of the period, written the first time it is used.
The run writes, in --run:

    celerity.parquet     every river's celerity, k, and x, its stretch, and its multiplier: the fit, and the start of
                         the next run's --start-from
    stretches.parquet    each stretch: its gauged river, level, rivers, multipliers, and what happened to it
    gauge_kge.parquet    each gauge's KGE and its parts with the v3 network (0.5 m/s), --equations, the start, and the
                         fit
    simulated.npy        (start and fit, gauges, days) daily discharge at the gauges, with days.npy and gauges.parquet
    history.csv          each grid routed: level, size, round, stretches moved, mean KGE of the level's gauges
    levels/              the multipliers after each level, so an interrupted run started again resumes after the last

A run started again with the same arguments resumes after its last level written, and a finished run is left as it is.
Every routed set holds the runoff of the whole period in memory, about 2.8 GB a year at the 80,000 ERA5 cells the
gauges of 2000-2003 drain, and each of --concurrent sets a month of discharge of every river.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from river_route.calibration import Calibrater
from river_route.metrics import paired_moments

from rfs_calibration.routing.common import PARTS, base_celerity, load, read_metadata, summary

logger = logging.getLogger('stretches')



class StretchMultipliers:
    """
    The k and x of every river from a celerity of each river times the multiplier of its stretch and size, which theta
    holds, held within the celerity bounds except on lakes, which may be slower than the floor.
    """

    def __init__(self, area, length, celerity, codes, size, lake, bounds, fixed_x):
        self.area = np.asarray(area, dtype=np.float64)
        self.length = np.asarray(length, dtype=np.float64)
        self.base = np.asarray(celerity, dtype=np.float64)  # (n,) each river's celerity at multiplier 1, in m/s
        self.codes = np.asarray(codes, dtype=np.int64)  # (n,) each river's value of theta, -1 for none
        self.size = int(size)
        self.lake = np.asarray(lake, dtype=bool)
        self.bounds = bounds
        self.fixed_x = fixed_x

    def celerity(self, theta: np.ndarray) -> np.ndarray:
        celerity = self.base * np.append(np.asarray(theta, dtype=np.float64), 1.0)[self.codes]
        return np.where(self.lake, celerity, np.clip(celerity, *self.bounds))

    def k_x(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.length / self.celerity(theta), np.full(self.area.shape, self.fixed_x)


def kge_parts(observed: np.ndarray, simulated: np.ndarray, min_days: int) -> np.ndarray:
    """(4, gauges) the KGE (2012), r, beta, and gamma of each gauge, NaN with fewer than min_days paired days."""
    mean_o, mean_s, std_o, std_s, r, _ = np.moveaxis(paired_moments(observed, simulated, min_days), -1, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        beta = mean_s / mean_o
        gamma = (std_s / mean_s) / (std_o / mean_o)
    defined = (std_o > 0) & (std_s > 0) & (mean_o != 0) & (mean_s != 0)
    beta, gamma = np.where(defined, beta, np.nan), np.where(defined, gamma, np.nan)
    kge = 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)
    return np.stack((kge, r, beta, gamma))


def route(problem: Calibrater, thetas: np.ndarray, batch: int, min_days: int, keep: bool = False):
    """(sets, 4, gauges) the KGE and its parts of every set, routed batch sets at a time, and with keep their daily
    discharge at the gauges."""
    parts, simulated = [], []
    for i in range(0, len(thetas), batch):
        routed = problem.simulate(problem.prepare(thetas[i : i + batch]))
        parts.extend(kge_parts(problem.observed, s[:, problem.scored], min_days) for s in routed)
        if keep:
            simulated.append(routed)
    return np.stack(parts), (np.concatenate(simulated) if keep else None)


def stretches_of(network, site_rows: np.ndarray):
    """
    The stretch of each river and the level of each gauged river.

    Args:
        network: the network, in DFS order
        site_rows: (sites,) the row of each gauged river

    Returns:
        tuple: (n,) the site each river belongs to, -1 for none; (sites,) the level of each site; (sites,) the first
            row of each site's watershed
    """
    upstream = network.upstream_counts
    first_row = site_rows - upstream[site_rows]
    label = np.full(network.size, -1, dtype=np.int64)
    # watersheds nest, so the smaller ones written after the larger take their own rivers
    for site in np.argsort(-upstream[site_rows], kind='stable'):
        label[first_row[site] : site_rows[site] + 1] = site
    downstream = network.downstream_indices[site_rows]
    parent = np.where(downstream >= 0, label[np.maximum(downstream, 0)], -1)
    level = np.zeros(site_rows.shape[0], dtype=np.int64)
    for site in np.argsort(site_rows):  # every site upstream of another has a lower row
        if parent[site] >= 0:
            level[parent[site]] = max(level[parent[site]], level[site] + 1)
    return label, level, first_row


def choose(kge, start, gauges, local, n_sites, center, tolerance):
    """
    The candidate each site of a level takes: the one of the highest mean KGE of its gauges at which none of its
    gauges is below its starting KGE, if that beats the current candidate, center, by more than tolerance.

    Args:
        kge: (candidates, gauges) the KGE of every gauge with each candidate
        start: (gauges,) the starting KGE of every gauge
        gauges: (g,) the gauges of the level's sites
        local: (g,) the site, of the level's n_sites, of each of them

    Returns:
        tuple: (n_sites,) the candidate of each site, (n_sites,) whether it moved
    """
    values = kge[:, gauges]
    below = ~(values >= start[gauges])  # NaN is below
    totals, bad = np.zeros((kge.shape[0], n_sites)), np.zeros((kge.shape[0], n_sites))
    np.add.at(totals.T, local, np.nan_to_num(values).T)
    np.add.at(bad.T, local, below.T)
    score = np.where(bad == 0, totals / np.bincount(local, minlength=n_sites), -np.inf)
    best = np.argmax(score, axis=0)
    best_score = score[best, np.arange(n_sites)]
    moved = np.isfinite(best_score) & (best_score > score[center] + tolerance)
    return np.where(moved, best, center), moved


def grids(args) -> list[np.ndarray]:
    """The multipliers of each round, the coarse grid then each finer one, each odd in size with 1 at its center."""
    result, span = [], args.factor_range
    for size in [args.grid_size] + [args.refine_grid_size] * args.refine_rounds:
        size += 1 - size % 2
        grid = np.geomspace(1 / span, span, size)
        grid[size // 2] = 1.0
        result.append(grid)
        span = grid[size // 2 + 1]  # the next grid spans one step of this one either way
    return result


def fit_level(problem, args, theta, sites, n_sizes, codes, site_gauges, start, now, history, level, note=''):
    """Fit the stretches of the given sites of one level in place in theta, and the KGE now of their gauges in now.
    Returns which sites moved."""
    gauges = np.concatenate([site_gauges[site] for site in sites])
    local = np.repeat(np.arange(len(sites)), [len(site_gauges[site]) for site in sites])
    moved_any = np.zeros(len(sites), dtype=bool)
    for size in range(n_sizes):
        params = np.asarray(sites) * n_sizes + size
        if not np.isin(codes, params).any():
            continue
        coarse, *finer = grids(args)
        # the coarse grid, again around the stretches that took one of its ends, then each finer grid
        grid, active, round_, expansions = coarse, np.ones(len(sites), dtype=bool), 0, 0
        while grid is not None:
            started = time.perf_counter()
            thetas = np.repeat(theta[None], len(grid), axis=0)
            thetas[:, params[active]] = theta[params[active]] * grid[:, None]
            kge = route(problem, thetas, args.concurrent, args.min_days)[0][:, 0]
            chosen, moved = choose(kge, start, gauges, local, len(sites), len(grid) // 2, args.tolerance)
            theta[params] *= grid[chosen]
            now[gauges] = kge[chosen[local], gauges]
            moved_any |= moved
            history.append(
                {
                    'level': level,
                    'size': size,
                    'round': round_,
                    'note': note,
                    'sites': len(sites),
                    'moved': int(moved.sum()),
                    'mean_kge_start': float(np.nanmean(start[gauges])),
                    'mean_kge_now': float(np.nanmean(now[gauges])),
                    'seconds': time.perf_counter() - started,
                }
            )
            logger.info(
                f'  level {level}{note} size {size} round {round_}: {int(moved.sum())} of {len(sites)} stretches '
                f'moved, mean KGE of their gauges {np.nanmean(start[gauges]):.4f} at the start, now '
                f'{np.nanmean(now[gauges]):.4f} ({time.perf_counter() - started:.0f} s)'
            )
            round_ += 1
            at_end = moved & ((chosen == 0) | (chosen == len(grid) - 1))
            if grid is coarse and at_end.any() and expansions < args.expand_rounds:
                active, expansions = at_end, expansions + 1
            else:
                grid, active = (finer.pop(0) if finer else None), np.ones(len(sites), dtype=bool)
    return moved_any


def revert_children(problem, args, theta, violators, children, inside, site_gauges, start, now, n_sizes, status):
    """
    Bring each gauge of violators back to its starting KGE by reverting as little upstream as needed, in place in theta
    and now: the watersheds of its children, the gauged sites just upstream of it, smallest gain first, one more at a
    time, and with or without its own multiplier returned to 1. Every candidate of every violator is routed together,
    since their watersheds do not overlap, and each violator takes the first that brings all its gauges back. Reverting
    every child and its own multiplier is the start of its whole watershed, so one always does.
    """

    def gain(site) -> float:
        return float(sum(np.nansum(now[site_gauges[u]] - start[site_gauges[u]]) for u in inside(site)))

    orders = {d: sorted(children[d], key=gain) for d in violators}
    n_max = max((len(order) for order in orders.values()), default=0)
    candidates = [(k, own) for k in range(n_max + 1) for own in (False, True) if k or own]
    thetas = np.repeat(theta[None], len(candidates), axis=0)
    for c, (k, own) in enumerate(candidates):
        for d in violators:
            for child in orders[d][:k]:
                for u in inside(child):
                    thetas[c, u * n_sizes : (u + 1) * n_sizes] = 1.0
            if own:
                thetas[c, d * n_sizes : (d + 1) * n_sizes] = 1.0
    kge = route(problem, thetas, args.concurrent, args.min_days)[0][:, 0]
    for d in violators:
        gauges = site_gauges[d]
        recovered = [c for c in range(len(candidates)) if np.all(kge[c, gauges] >= start[gauges])]
        k, own = candidates[recovered[0]] if recovered else (len(orders[d]), True)  # else the whole watershed
        for child in orders[d][:k]:
            for u in inside(child):
                theta[u * n_sizes : (u + 1) * n_sizes] = 1.0
                now[site_gauges[u]] = start[site_gauges[u]]
                status[u] = 'reverted by a gauge downstream'
        if own:
            theta[d * n_sizes : (d + 1) * n_sizes] = 1.0
        now[gauges] = kge[recovered[0], gauges] if recovered else start[gauges]
        status[d] = f'reverted {k} of {len(orders[d])} upstream' + (' and itself' if own else '')
    return


def write_atomic(path: Path, write) -> None:
    """Write a file by a function of a path, under a .partial name renamed into place when complete."""
    partial = path.with_name(path.name + '.partial')
    write(partial)
    partial.rename(path)


def save_arrays(path: Path, **arrays) -> None:
    """Save arrays to an .npz file at exactly this path, which np.savez would otherwise give the .npz suffix."""
    with path.open('wb') as file:
        np.savez(file, **arrays)


def main(args: argparse.Namespace) -> None:
    for name in ('inputs', 'run', 'hydrography', 'routing', 'forcings', 'gauges', 'equations', 'start_from'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    arguments = {k: str(v) for k, v in vars(args).items()}
    if (args.run / 'celerity.parquet').exists():
        logger.info(f'{args.run} is finished; nothing to do')
        return
    if args.run.exists():
        written = json.loads((args.run / 'arguments.json').read_text())
        if written != arguments:
            raise FileExistsError(f'{args.run} exists with other arguments; name this run a new folder')
        logger.info(f'Resuming {args.run}')
    else:
        args.run.mkdir(parents=True)
        (args.run / 'arguments.json').write_text(json.dumps(arguments, indent=2))
        logger.info(f'Writing this run to {args.run}')
    (args.run / 'levels').mkdir(exist_ok=True)
    started_all = time.perf_counter()

    metadata, lakes = read_metadata(args.hydrography)
    network, gauges, runoff = load(args, args.inputs, args.start, args.score_start, args.end)
    rows = metadata.set_index('riverId').reindex(network.river_ids)
    area, length = rows['DSContArea'].to_numpy(), rows['Length'].to_numpy()
    lake = np.isin(network.river_ids, list(lakes))
    bounds = (args.celerity_min, args.celerity_max)
    celerity = base_celerity(args, network, metadata, lakes, args.start_from)
    global_celerity = base_celerity(args, network, metadata, lakes, None)
    none = np.full(network.size, -1)
    references = {
        'v3': StretchMultipliers(area, length, np.full(network.size, 0.5), none, 0, lake, bounds, args.fixed_x),
        'base': StretchMultipliers(area, length, global_celerity, none, 0, lake, bounds, args.fixed_x),
    }

    with Calibrater(
        network,
        references['v3'],
        gauges,
        runoff,
        score_start=args.score_start,
        concurrent=args.concurrent,
        threads=args.threads,
        min_days=args.min_days,
    ) as problem:
        # the KGE of the v3 network and of the global equations, for the record
        reference_parts = {}
        for name, parameterization in references.items():
            problem.parameterization = parameterization
            reference_parts[name] = route(problem, np.empty((1, 0)), args.concurrent, args.min_days)[0][0]

        # the stretches of the gauges scored at the start
        starting = StretchMultipliers(area, length, celerity, none, 0, lake, bounds, args.fixed_x)
        problem.parameterization = starting
        start_parts, _ = route(problem, np.empty((1, 0)), args.concurrent, args.min_days)
        start = start_parts[0, 0]
        area_km2 = area[problem.observation_rows] / 1e6
        scored = np.isfinite(start) & (area_km2 >= args.min_area_km2)
        site_rows, gauge_site = np.unique(problem.observation_rows[scored], return_inverse=True)
        site_of_gauge = np.full(start.shape[0], -1)
        site_of_gauge[scored] = gauge_site
        site_gauges = [np.flatnonzero(site_of_gauge == site) for site in range(site_rows.shape[0])]
        if site_rows.size == 0:
            # no gauge of the basin can be scored (too few observed days, or too small): nothing to fit, so its fit
            # is its start, written as a finished run so routing_parameters.py takes it like any other
            logger.info(f'{network.size} rivers, {start.shape[0]} gauges but none scored: the fit is the start')
            write_atomic(
                args.run / 'celerity.parquet',
                lambda path: pd.DataFrame(
                    {
                        'riverId': network.river_ids,
                        'celerity': celerity,
                        'muskingumK': length / celerity,
                        'x': np.full(network.size, args.fixed_x),
                        'stretch': np.full(network.size, -1),
                        'multiplier': np.ones(network.size),
                    }
                ).to_parquet(path, index=False),
            )
            logger.info(f'Wrote {args.run} in {time.perf_counter() - started_all:.0f} s')
            return
        label, level, first_row = stretches_of(network, site_rows)
        splits = sorted(args.size_split_km2)
        n_sizes = len(splits) + 1
        size = np.searchsorted(splits, area / 1e6, side='right')
        codes = np.where(label >= 0, label * n_sizes + size, -1)
        parameterization = StretchMultipliers(
            area, length, celerity, codes, site_rows.shape[0] * n_sizes, lake, bounds, args.fixed_x
        )
        problem.parameterization = parameterization
        n_levels = int(level.max()) + 1
        logger.info(
            f'{network.size} rivers, {int(scored.sum())} gauges scored on {site_rows.shape[0]} rivers in {n_levels} '
            f'levels, {int((label >= 0).sum())} rivers in their stretches, {parameterization.size} multipliers; '
            f'median KGE of the gauges scored: v3 {np.nanmedian(reference_parts["v3"][0][scored]):.4f}, base '
            f'{np.nanmedian(reference_parts["base"][0][scored]):.4f}, start {np.nanmedian(start[scored]):.4f}'
        )

        theta = np.ones(parameterization.size)
        now = start.copy()
        status = np.full(site_rows.shape[0], 'kept', dtype='<U80')
        history = []
        done = sorted((args.run / 'levels').glob('level_*.npz'))
        first_level = 0
        if done:
            saved = np.load(done[-1])
            theta, now, status = saved['theta'], saved['now'], saved['status']
            first_level = int(saved['level']) + 1
            if (args.run / 'history.csv').exists():
                history = pd.read_csv(args.run / 'history.csv').to_dict('records')
            logger.info(f'Resuming at level {first_level} from {done[-1]}')

        for lv in range(first_level, n_levels):
            sites = np.flatnonzero(level == lv)
            logger.info(f'Level {lv} of {n_levels - 1}: {len(sites)} stretches')
            moved = fit_level(problem, args, theta, sites, n_sizes, codes, site_gauges, start, now, history, lv)
            status[sites[moved]] = 'improved'
            # a gauge its own stretch could not bring back to its start returns its whole watershed to the start
            gauges_of = [site_gauges[site] for site in sites]
            worse = np.array([np.any(~(now[g] >= start[g])) for g in gauges_of], dtype=bool)
            if worse.any() and args.revert == 'children':
                downstream = network.downstream_indices[site_rows]
                parent = np.where(downstream >= 0, label[np.maximum(downstream, 0)], -1)

                def inside(site):
                    return np.flatnonzero((site_rows >= first_row[site]) & (site_rows <= site_rows[site]))

                violators = list(sites[worse])
                children = {d: list(np.flatnonzero(parent == d)) for d in violators}
                revert_children(
                    problem, args, theta, violators, children, inside, site_gauges, start, now, n_sizes, status
                )
                logger.info(f'  {len(violators)} stretches below their start reverted as little upstream as needed')
                refit = sites[worse]
                moved = fit_level(
                    problem, args, theta, refit, n_sizes, codes, site_gauges, start, now, history, lv, ' (again)'
                )
                for d in refit[moved]:
                    status[d] = f'{status[d]}, then improved alone'
            elif worse.any():
                for site in sites[worse]:
                    inside = np.flatnonzero((site_rows >= first_row[site]) & (site_rows <= site_rows[site]))
                    for upstream in inside:
                        theta[upstream * n_sizes : (upstream + 1) * n_sizes] = 1.0
                        now[site_gauges[upstream]] = start[site_gauges[upstream]]
                        if upstream != site:
                            status[upstream] = 'reverted by a gauge downstream'
                    status[site] = 'reverted'
                logger.info(f'  {int(worse.sum())} stretches below their start returned their watersheds to it')
                refit = sites[worse]
                moved = fit_level(
                    problem, args, theta, refit, n_sizes, codes, site_gauges, start, now, history, lv, ' (again)'
                )
                status[refit[moved]] = 'reverted, then improved alone'
            write_atomic(
                args.run / 'levels' / f'level_{lv:03d}.npz',
                lambda path, lv=lv: save_arrays(path, theta=theta, now=now, status=status, level=lv),
            )
            write_atomic(args.run / 'history.csv', lambda path: pd.DataFrame(history).to_csv(path, index=False))

        # the start and the fit routed once more, together, as the record and the check that no gauge got worse
        parts, simulated = route(
            problem, np.vstack((np.ones(parameterization.size), theta)), args.concurrent, args.min_days, keep=True
        )
        days = problem.days

    final = parts[1, 0]
    worse = scored & ~(final >= start - args.check_tolerance)
    logger.info(
        f'{int(worse.sum())} gauges scored ended below their starting KGE by more than {args.check_tolerance:g}'
        + (f': gids {gauges.locations["gid"].to_numpy()[worse].tolist()}' if worse.any() else '')
    )

    fitted = parameterization.celerity(theta)
    multiplier = np.append(theta, 1.0)[codes]
    np.save(args.run / 'simulated.npy', simulated)
    np.save(args.run / 'days.npy', days)
    gauges.locations.to_parquet(args.run / 'gauges.parquet', index=False)
    stretches = pd.DataFrame(
        {
            'riverId': network.river_ids[site_rows],
            'level': level,
            'rivers': np.bincount(label[label >= 0], minlength=site_rows.shape[0]),
            'gauges': [len(g) for g in site_gauges],
            'area_km2': area[site_rows] / 1e6,
            'status': status,
            'kge_start': [float(np.mean(start[g])) for g in site_gauges],
            'kge_fit': [float(np.mean(final[g])) for g in site_gauges],
        }
    )
    for s in range(n_sizes):
        name = 'multiplier' if n_sizes == 1 else f'multiplier_size{s}'
        stretches[name] = theta[np.arange(site_rows.shape[0]) * n_sizes + s]
    stretches.to_parquet(args.run / 'stretches.parquet', index=False)

    # columns named as compare_kge.py names them, period_<set>_<part>, so its summary reads them
    table = gauges.locations.assign(area_km2=area_km2, scored=scored, period_days=scored.astype(np.int64))
    for name, values in (*reference_parts.items(), ('start', parts[0]), ('fit', parts[1])):
        for part, value in zip(PARTS, values, strict=True):
            table[f'period_{name}_{part}'] = value
    table.to_parquet(args.run / 'gauge_kge.parquet', index=False)
    for before in ('v3', 'base', 'start'):
        logger.info(f'KGE from {args.score_start} up to {args.end}, ' + summary(table, 'period', [before, 'fit']))
    logger.info(f'Stretches: {stretches["status"].value_counts().to_dict()}')

    # the fit, written last, marks the run finished
    write_atomic(
        args.run / 'celerity.parquet',
        lambda path: pd.DataFrame(
            {
                'riverId': network.river_ids,
                'celerity': fitted,
                'muskingumK': length / fitted,
                'x': np.full(network.size, args.fixed_x),
                'stretch': np.where(label >= 0, network.river_ids[site_rows][np.maximum(label, 0)], -1),
                'multiplier': multiplier,
            }
        ).to_parquet(path, index=False),
    )
    logger.info(f'Wrote {args.run} in {time.perf_counter() - started_all:.0f} s')
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, required=True, help='folder of the prepared inputs of the period')
    parser.add_argument('--run', type=Path, required=True, help='folder this run writes, or resumes')
    parser.add_argument('--equations', type=Path, required=True,
                        help='the regional equations, config/routing_equations.json')
    parser.add_argument('--start-from', type=Path, help='an earlier fit of this script whose celerity to start from')
    parser.add_argument('--start', default='1999-07-01', help='the first hour routed')
    parser.add_argument('--score-start', default='2000-01-01', help='the first day scored')
    parser.add_argument('--end', default='2004-01-01', help='the hour after the last routed and scored')
    parser.add_argument(
        '--size-split-km2', type=float, nargs='*', default=[], help='drainage areas dividing each stretch by size'
    )
    parser.add_argument('--factor-range', type=float, default=4.0, help='the coarse grid spans 1/range to range')
    parser.add_argument('--grid-size', type=int, default=17, help='multipliers of the coarse grid, odd')
    parser.add_argument(
        '--expand-rounds', type=int, default=4, help='coarse grids again around stretches that take one of its ends'
    )
    parser.add_argument('--refine-rounds', type=int, default=2, help='finer grids after the coarse one')
    parser.add_argument('--refine-grid-size', type=int, default=9, help='multipliers of each finer grid, odd')
    parser.add_argument(
        '--revert',
        choices=('watershed', 'children'),
        default='watershed',
        help='what a gauge below its start returns to the start: its whole watershed, or as few of the watersheds of '
        'the gauges just upstream of it as bring it back',
    )
    parser.add_argument('--tolerance', type=float, default=1e-4, help='least rise of mean KGE that moves a stretch')
    parser.add_argument(
        '--check-tolerance', type=float, default=1e-6, help='KGE below the start reported as worse in the final check'
    )
    parser.add_argument('--celerity-min', type=float, default=0.2, help='floor of every celerity but lakes, m/s')
    parser.add_argument('--celerity-max', type=float, default=2.0, help='ceiling of every celerity but lakes, m/s')
    parser.add_argument('--fixed-x', type=float, default=0.2, help='every river x')
    parser.add_argument('--min-area-km2', type=float, default=0, help='smallest drainage area of a gauge fitted')
    parser.add_argument('--min-days', type=int, default=365, help='fewest observed days a gauge is kept or scored with')
    parser.add_argument('--hydrography', type=Path, required=True, help='the published v3 hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True,
                        help='the routing folder of inputs/: the reference network and the ERA5 grid weights')
    parser.add_argument('--gauges', type=Path, required=True, help='gauge database')
    parser.add_argument('--forcings', type=Path, required=True, help='folder of yearly ERA5 runoff stores, <year>.zarr')
    parser.add_argument('--concurrent', type=int, default=15, help='sets routed at once')
    parser.add_argument('--threads', type=int, default=2, help='threads each set is routed on')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    main(parser.parse_args())

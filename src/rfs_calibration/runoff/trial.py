"""
Training the correction over every basin: a trial, in paths.trial(name).

Each basin is trained on its own (river losses fitted, then its areas trained, then scored), compute.jobs basins at a
time, the most work first (cells times fitted gauges). The compute.giants heaviest basins run in a pool of their own
with compute.giant_jobs processes, every level on the GPU, while the rest train beside them. A basin writes
basins/<basin>/:

    scores.parquet        every gauge's scores (scores.score), raw and corrected, train and test periods
    events.parquet        every gauge's event counts (scores.event_counts)
    params.npz            every cell's (area parameters, share) rows, its mean depth mu and its area in km²; absent
                          when no area trained
    areas.parquet         each area's gauges, cells and km²
    losses.parquet        the river loss fits of its enabled gauges; river_losses.parquet the kept ones by river
    summary.json          its size and time; error.txt instead when it failed

A trial that stopped continues where it stopped when run again: a basin with a summary is skipped. Then merge writes
the trial's scores.parquet, events.parquet, and correction.npz, each grid cell's rows from the basin holding the most
of it.
"""

import ctypes
import gc
import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from rfs_calibration.runoff.basins import BasinInputs, load_basin, model_rows
from rfs_calibration.runoff.config import DAYS, Compute, Options, Paths, period_masks
from rfs_calibration.runoff.inputs import RUNOFF

logger = logging.getLogger(__name__)
_STATE: dict = {}


def train(paths: Paths, name: str, options: Options, compute: Compute, basins: list[int] | None = None) -> None:
    """Train the trial over every basin, or those given, and merge it; a trial with done.txt is finished and left as it
    is (delete done.txt to train the basins that failed)."""
    trial_dir = paths.trial(name)
    if (trial_dir / 'done.txt').exists():
        logger.info(f'{name}: finished, {(trial_dir / "done.txt").read_text().strip()}')
        return
    (trial_dir / 'basins').mkdir(parents=True, exist_ok=True)
    (trial_dir / 'options.json').write_text(json.dumps(asdict(options), indent=1))
    table = pd.read_parquet(paths.inputs / 'basins.parquet')
    if basins:
        table = table[table['basin'].isin(basins)]
    table = table.assign(work=table['n_cells'] * (1 + table['n_fitted'])).sort_values('work', ascending=False)
    giant_work = table['work'].nlargest(compute.giants).min() if compute.giants else np.inf
    todo = [r for r in table.to_dict('records')
            if not (trial_dir / 'basins' / str(r['basin']) / 'summary.json').exists()]
    small = [r for r in todo if r['work'] < giant_work]
    giant = [r for r in todo if r['work'] >= giant_work]
    giant_jobs = min(compute.giant_jobs, compute.jobs)
    pools = [(False, small, compute.jobs - giant_jobs if small and giant else compute.jobs), (True, giant, giant_jobs)]
    stages = [pools] if small and giant else [[pool] for pool in pools[::-1]]
    logger.info(f'{name}: {len(todo)} of {table.shape[0]} basins to train, {len(giant)} of them giant')
    started = time.perf_counter()
    for stage in stages:
        stage = [(is_giant, records, jobs) for is_giant, records, jobs in stage if records]
        executors, futures = [], {}
        try:
            for is_giant, records, jobs in stage:
                executor = ProcessPoolExecutor(jobs, initializer=_init, initargs=(paths, compute.mps_limit))
                executors.append(executor)
                for r in records:
                    futures[executor.submit(_task, r, paths, name, options, compute, is_giant)] = is_giant
            for i, future in enumerate(as_completed(futures), 1):
                message = future.result()
                if 'ERROR' in message or i % 100 == 0 or futures[future]:
                    logger.info(f'[{i}/{len(futures)} {time.perf_counter() - started:.0f} s] {message}')
        finally:
            for executor in executors:
                executor.shutdown()
    merge(trial_dir)
    errors = sum(not (p.parent / 'summary.json').exists() for p in (trial_dir / 'basins').glob('*/error.txt'))
    (trial_dir / 'done.txt').write_text(f'{table.shape[0]} basins, {errors} errors\n')
    logger.info(f'{name}: done in {time.perf_counter() - started:.0f} s, {errors} errors')


def _init(paths: Paths, mps_limit: float) -> None:
    """A worker: its share of the GPU's memory, lowest priority, one thread, and the global inputs (memory-mapped)."""
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    # a basin that needs more GPU memory than its share fails with an out-of-memory error in its error.txt, instead of
    # the machine running out of memory
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = str(mps_limit)
    os.environ['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = str(0.8 * mps_limit)
    os.nice(15)
    import torch

    torch.set_num_threads(1)
    _STATE['network'] = pd.read_parquet(paths.network)
    _STATE['weights'] = dict(np.load(paths.inputs / 'river_weights.npz'))
    _STATE['runoff'] = np.load(paths.inputs / RUNOFF, mmap_mode='r')
    _STATE['observed'] = np.load(paths.inputs / 'observed.npy', mmap_mode='r')
    _STATE['gauges'] = pd.read_parquet(paths.inputs / 'gauges.parquet')


def _task(record: dict, paths: Paths, name: str, options: Options, compute: Compute, giant: bool) -> str:
    out = paths.trial(name) / 'basins' / str(record['basin'])
    try:
        inputs = load_basin(record, _STATE['network'], _STATE['weights'], _STATE['runoff'], _STATE['gauges'],
                            _STATE['observed'], options.split_cells)
        message = train_basin(paths, inputs, options, compute, giant, out)
        (out / 'error.txt').unlink(missing_ok=True)
        return message
    except Exception:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'error.txt').write_text(traceback.format_exc())
        return f'{record["basin"]}: ERROR {traceback.format_exc().splitlines()[-1]}'
    finally:
        _release_memory()


def _release_memory() -> None:
    """Hand the memory of the basin just trained back to the system: a worker otherwise keeps the memory of the largest
    basin it has trained."""
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    ctypes.CDLL('/usr/lib/libSystem.B.dylib').malloc_zone_pressure_relief(None, 0)


def train_basin(paths: Paths, inputs: BasinInputs, options: Options, compute: Compute, giant: bool, out: Path) -> str:
    """Fit a basin's river losses, train its areas, and write its outputs into out."""
    from rfs_calibration.runoff.responses import impulse_responses
    from rfs_calibration.runoff.river_losses import fit_basin_losses, losses_of
    from rfs_calibration.runoff.training import fit_basin

    started = time.perf_counter()
    messages = []
    responses = impulse_responses(inputs, paths.responses(options.split_cells))
    table = fit_basin_losses(paths, inputs, responses, options.train_all)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / 'losses.parquet')
    losses = None
    if table['kept'].astype(bool).any():
        losses = losses_of(table, inputs)
        per_river, _, reaches = losses
        river_ids = inputs.network['riverId'].to_numpy()
        gauge_of = {river: gauge for gauge, rivers in reaches.items() for river in rivers}
        pd.DataFrame([  # the losses production routes with (production.export_river_losses)
            {'riverId': int(river_ids[river]), 'gaugeRiverId': int(river_ids[gauge_of[river]]),
             'a': float(c[0]), 'b': float(c[1]), 'c': float(c[2]), 'cap': cap, 'share': share}
            for river, (_, cap, share, c) in sorted(per_river.items())
        ]).to_parquet(out / 'river_losses.parquet')
    result = fit_basin(inputs, responses, options, compute, losses, giant, messages.append)
    write_outputs(inputs, responses, result, losses, out)
    summary = {'basin': inputs.basin, 'n_rivers': int(inputs.next_local.shape[0]),
               'n_cells': int(inputs.cells.shape[0]), 'n_gauges': int(inputs.gauges.shape[0]),
               'n_areas': len(result['plan']['order']), 'seconds': time.perf_counter() - started, 'log': messages}
    (out / 'summary.json').write_text(json.dumps(summary))
    return f'{inputs.basin}: {summary["n_cells"]} cells {summary["n_gauges"]} gauges {summary["seconds"]:.0f} s'


def write_outputs(inputs: BasinInputs, responses, result: dict, losses: tuple | None, out: Path) -> None:
    """A trained basin's scores, event counts, parameters and areas."""
    import scipy.fft

    from rfs_calibration.runoff.responses import route_exact, routed_cells
    from rfs_calibration.runoff.scores import event_counts, score

    cells_of, h_of, captured = responses
    n_fft, n_days = result['n_fft'], len(DAYS)
    raw_spectra = scipy.fft.rfft(inputs.depth.astype(np.float32), n=n_fft, axis=1)
    flows = {'raw': [routed_cells(h_of[g], raw_spectra, cells_of[g], n_fft, n_days)
                      for g in range(inputs.gauges.shape[0])]}
    if losses:  # routed as production routes them: hourly over the whole basin, each losing river giving up its loss
        flows['corrected'] = list(route_exact(inputs, result['corrected'], losses[0]))
    else:
        new_spectra = scipy.fft.rfft(result['corrected'].astype(np.float32), n=n_fft, axis=1)
        flows['corrected'] = [routed_cells(h_of[g], new_spectra, cells_of[g], n_fft, n_days)
                              for g in range(inputs.gauges.shape[0])]
    gids = inputs.gauges['gid'].to_numpy()
    rows, events = [], []
    for g in range(inputs.gauges.shape[0]):
        for period, mask in period_masks().items():
            for runoff, series in flows.items():
                s = score(inputs.observed[g, mask], series[g][mask])
                if s:
                    rows.append({'basin': inputs.basin, 'gid': int(gids[g]), 'period': period, 'runoff': runoff,
                                 'fitted': bool(inputs.gauges['fitted'].iloc[g]), 'captured': float(captured[g]), **s})
        events += event_counts(int(gids[g]), inputs.observed[g].astype(np.float64),
                               {runoff: series[g] for runoff, series in flows.items()})
    pd.DataFrame(rows).to_parquet(out / 'scores.parquet')
    pd.DataFrame(events).to_parquet(out / 'events.parquet')
    plan, params = result['plan'], result['params']
    pair_cell, pair_area, pair_share = model_rows(plan)
    kept = np.isin(pair_area, list(params))
    order = np.argsort(pair_cell[kept], kind='stable')
    pair_cell, pair_area, pair_share = pair_cell[kept][order], pair_area[kept][order], pair_share[kept][order]
    fitted_cells = np.zeros(inputs.cells.shape[0], dtype=bool)
    fitted_cells[pair_cell] = True
    cell_km2 = np.bincount(inputs.cell, weights=inputs.weight.astype(np.float64), minlength=inputs.cells.shape[0]) / 1e6
    if params:  # a basin whose only gauges are left out of training has no model
        np.savez(out / 'params.npz', cells=inputs.cells[fitted_cells], mu=result['mu'][fitted_cells],
                 cell_km2=cell_km2[fitted_cells], pair_cell=np.cumsum(fitted_cells)[pair_cell] - 1,
                 pair_share=pair_share.astype(np.float32),
                 **{f'p_{k}': np.stack([params[a][k] for a in pair_area]) for k in ('w1', 'b1', 'w2', 'b2')})
    owner = plan['cell_owner']
    pd.DataFrame([{'basin': inputs.basin, 'area': int(a), 'gids': gids[plan['gauge_area'] == a].tolist(),
                   'cells': int((owner == a).sum()), 'km2': float(cell_km2[owner == a].sum())}
                  for a in plan['order']]).to_parquet(out / 'areas.parquet')


def merge(trial_dir: Path) -> None:
    """The trial's scores and event counts, and correction.npz: each grid cell's rows from the basin holding the most
    of it (a split cell's pieces lie in one basin; the piece with the most area is taken)."""
    basins_dir = trial_dir / 'basins'
    for table in ('scores', 'events'):
        parts = [pd.read_parquet(p) for p in basins_dir.glob(f'*/{table}.parquet')]
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(trial_dir / f'{table}.parquet')
    parts = [dict(np.load(p)) for p in basins_dir.glob('*/params.npz')]
    if not parts:
        return
    cells = np.concatenate([p['cells'] for p in parts])
    order = np.lexsort((-np.concatenate([p['cell_km2'] for p in parts]), cells))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = cells[order][1:] != cells[order][:-1]
    chosen = order[first]
    offsets = np.cumsum([0] + [p['cells'].size for p in parts])
    pair_row = np.concatenate([p['pair_cell'] + o for p, o in zip(parts, offsets[:-1], strict=True)])
    position = np.full(cells.size, -1)
    position[chosen] = np.arange(chosen.size)
    kept = position[pair_row] >= 0
    rows = np.argsort(position[pair_row[kept]], kind='stable')
    merged = {k[2:]: np.concatenate([p[k] for p in parts])[kept][rows] for k in ('p_w1', 'p_b1', 'p_w2', 'p_b2')}
    np.savez(trial_dir / 'correction.npz', cells=cells[chosen], mu=np.concatenate([p['mu'] for p in parts])[chosen],
             pair_cell=position[pair_row[kept]][rows],
             pair_share=np.concatenate([p['pair_share'] for p in parts])[kept][rows], **merged)

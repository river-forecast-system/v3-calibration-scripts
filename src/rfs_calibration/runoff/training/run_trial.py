"""
Run one trial of the runoff bias correction over every planned basin, --jobs basins at a time, largest first, then
merge the basins into the trial's scores and its global correction.

Responses depend only on the routing, so they are cached in work/responses/<routing>/ and shared by every trial of that
routing. A trial that stopped is continued by running it again: basins with a summary are skipped.

3_runoff_calibration/run_production.sh holds the production settings, T61's, trained on every year.

--routing calibrated, the default, routes the k and x of routing/global/network.parquet, the calibrated routing of
2_routing_calibration/5_routing_parameters.py, which production routes with; any other value is a parquet of riverId,
muskingumK, muskingumX in $RUNOFF_WORK/routing/<value>.parquet. The responses of a routing are cached under its name,
so after network.parquet changes, delete responses/calibrated* before training again.
"""

import argparse
import json
import ctypes
import gc
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from rfs_calibration.runoff.config import GLOBAL, TRIALS, WORK, read_network

logger = logging.getLogger('run_trial')


def torch_mps_available() -> bool:
    import torch

    return torch.backends.mps.is_available()
_STATE = {}


def _init(routing: str, mps_limit: float = 0.15) -> None:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    # each worker's GPU memory is capped (a share of what Metal recommends for the whole GPU): a basin that needs more
    # fails with an out-of-memory error, recorded in its error.txt, instead of the machine running out of memory
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = str(mps_limit)
    os.environ['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = str(0.8 * mps_limit)  # must not exceed the cap
    os.nice(15)  # anything else on the machine, such as the daily forecast, goes first
    import torch

    torch.set_num_threads(1)
    network = read_network()
    if routing != 'calibrated':
        params = pd.read_parquet(WORK / 'routing' / f'{routing}.parquet').set_index('riverId')
        network['muskingumK'] = params['muskingumK'].reindex(network['riverId']).to_numpy()
        network['muskingumX'] = params['muskingumX'].reindex(network['riverId']).to_numpy()
    _STATE['network'] = network
    _STATE['weights'] = dict(np.load(GLOBAL / 'river_weights.npz'))
    _STATE['era5'] = np.load(GLOBAL / 'era5_daily.npy', mmap_mode='r')
    _STATE['observed'] = np.load(GLOBAL / 'observed.npy', mmap_mode='r')
    _STATE['gauges'] = pd.read_parquet(GLOBAL / 'gauges.parquet')


def _task(record: dict, responses_dir: str, out_dir: str, options: dict) -> str:
    from rfs_calibration.runoff.training.basin import basin_inputs, run_basin

    out = Path(out_dir) / str(record['basin'])
    try:
        inputs = basin_inputs(pd.Series(record), _STATE['network'], _STATE['weights'], _STATE['era5'],
                              _STATE['gauges'], _STATE['observed'], options.get('split_cells', False))
        message = run_basin(inputs, Path(responses_dir) / f'{record["basin"]}.npz', out, options)
        (out / 'error.txt').unlink(missing_ok=True)  # an earlier failure of this basin is now resolved
        return message
    except Exception:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'error.txt').write_text(traceback.format_exc())
        return f'{record["basin"]}: ERROR {traceback.format_exc().splitlines()[-1]}'
    finally:
        _release_memory()


def _pack_task(records: list[dict], responses_dir: str, out_dir: str, options: dict) -> str:
    """Several small basins fitted as one pack (basin.run_pack), each written as _task writes one basin."""
    from rfs_calibration.runoff.training.basin import basin_inputs, run_pack

    outs = [Path(out_dir) / str(r['basin']) for r in records]
    try:
        parts = [basin_inputs(pd.Series(r), _STATE['network'], _STATE['weights'], _STATE['era5'], _STATE['gauges'],
                              _STATE['observed'], options.get('split_cells', False))
                 for r in records]
        message = run_pack(parts, [Path(responses_dir) / f'{r["basin"]}.npz' for r in records], outs, options)
        for out in outs:
            (out / 'error.txt').unlink(missing_ok=True)
        return message
    except Exception:
        for out in outs:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'error.txt').write_text(traceback.format_exc())
        return f'pack {records[0]["basin"]}..: ERROR {traceback.format_exc().splitlines()[-1]}'
    finally:
        _release_memory()


def packs_of(records: list[dict], pack_cells: int) -> list[list[dict]]:
    """Records in packs of about pack_cells ERA5 cells, in their order."""
    packs, pack, cells = [], [], 0
    for r in records:
        pack.append(r)
        cells += int(r['n_cells'])
        if cells >= pack_cells:
            packs.append(pack)
            pack, cells = [], 0
    return packs + ([pack] if pack else [])


def _release_memory() -> None:
    """Hand the freed memory of the basin just routed back to the system: a worker otherwise keeps the memory of the
    largest basin it has routed, and idle workers holding a giant's tens of GB starve the trial after it.
    (ProcessPoolExecutor's max_tasks_per_child would replace workers instead, but it hangs the pool.)"""
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():  # the GPU memory PyTorch keeps cached for reuse, back to the system
            torch.mps.empty_cache()
    except (ImportError, RuntimeError):
        pass
    try:
        ctypes.CDLL('/usr/lib/libSystem.B.dylib').malloc_zone_pressure_relief(None, 0)
    except (OSError, AttributeError):
        pass


def merge(trial_dir: Path) -> None:
    """The trial's scores of every basin, and its global correction: each cell's (area parameters, share) pairs from
    the basin where it has the most area."""
    basins_dir = trial_dir / 'basins'
    scores = [pd.read_parquet(p) for p in basins_dir.glob('*/scores.parquet')]
    if scores:
        pd.concat(scores, ignore_index=True).to_parquet(trial_dir / 'scores.parquet')
    events = [pd.read_parquet(p) for p in basins_dir.glob('*/events.parquet')]
    if events:  # every gauge's event counts (scale.event_scores)
        pd.concat(events, ignore_index=True).to_parquet(trial_dir / 'events.parquet')
    summaries = [json.loads(p.read_text()) for p in basins_dir.glob('*/summary.json')]
    pd.DataFrame(summaries).drop(columns='log', errors='ignore').to_parquet(trial_dir / 'basins.parquet')
    parts = [dict(np.load(p)) for p in basins_dir.glob('*/params.npz')]
    parts = [p for p in parts if p['cells'].size]
    if not parts:
        return
    cells = np.concatenate([p['cells'] for p in parts])
    area = np.concatenate([p['cell_km2'] for p in parts])
    order = np.lexsort((-area, cells))
    first = np.ones(order.shape[0], dtype=bool)
    first[1:] = cells[order][1:] != cells[order][:-1]
    chosen = order[first]
    offsets = np.cumsum([0] + [p['cells'].size for p in parts])
    pair_row = np.concatenate([p['pair_cell'] + o for p, o in zip(parts, offsets)])
    position = np.full(cells.size, -1)
    position[chosen] = np.arange(chosen.size)
    kept = position[pair_row] >= 0
    order = np.argsort(position[pair_row[kept]], kind='stable')
    keys = [k for k in parts[0] if k.startswith('p_')]
    merged = {k[2:]: np.concatenate([p[k] for p in parts])[kept][order] for k in keys}
    merged['pair_cell'] = position[pair_row[kept]][order]
    merged['pair_share'] = np.concatenate([p['pair_share'] for p in parts])[kept][order]
    merged['mu'] = np.concatenate([p['mu'] for p in parts])[chosen]
    options = json.loads((trial_dir / 'options.json').read_text()) if (trial_dir / 'options.json').exists() else {}
    np.savez(trial_dir / 'correction.npz', cells=cells[chosen], model=parts[0]['model'],
             bound=float(options.get('bound', 0.0)), base_cap=float(options.get('base_cap', 0.0)),
             floor=float(options.get('floor', 0.0)), no_month=False, **merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trial', required=True)
    parser.add_argument('--routing', default='calibrated',
                        help='calibrated: network.parquet\'s k and x; else $RUNOFF_WORK/routing/<value>.parquet')
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--penalty', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=20, help='steps without improvement before an area stops')
    parser.add_argument('--kge-weight', type=float, default=1.0)
    parser.add_argument('--event-weight', type=float, default=0.0,
                        help='weight of 1 - soft F1 of the days above each gauge\'s --event-quantile (0: off)')
    parser.add_argument('--event-quantile', type=float, default=0.95)
    parser.add_argument('--out-penalty', type=float, default=0.0,
                        help='weight of the corrected depths\' squared log ratio to ERA5, a preference for ERA5')
    parser.add_argument('--bound', type=float, default=0.0,
                        help='bound B > 1 of the daily multiplier, between 1/B and B (0: unbounded)')
    parser.add_argument('--floor', type=float, default=0.0,
                        help='with --bound, F > 1 for a multiplier of at least 1/F instead of 1/B (0: F = B)')
    parser.add_argument('--base-cap', type=float, default=0.0,
                        help='cap of the baseflow term, in multiples of the cell\'s mean depth (0: uncapped)')
    parser.add_argument('--split-cells', action='store_true',
                        help='cut each ERA5 cell into one piece per area its rivers belong to, each corrected by its '
                             'own area (responses cached in <routing>-splitstem)')
    parser.add_argument('--no-merge', action='store_true',
                        help='keep every fitted gauge\'s area, however small, instead of merging an area under half a '
                             'median cell into the area downstream')
    parser.add_argument('--features', choices=('base', 'long'), default='base',
                        help='the runoff inputs of the MLP: base (lags 0-7 days, 14-, 30- and 90-day means), or long '
                             '(also 180- and 365-day means and 30- and 90-day minimums); training only, no export')
    parser.add_argument('--blend', type=float, default=0.0,
                        help='S > 0: a cell of which a gauged area holding the most of no cell holds at least share S '
                             'is corrected by the mix of the models of every area holding at least S of it, weighted by '
                             'share; every other cell by the model of the area holding the most of it (0: off)')
    parser.add_argument('--river-losses', default='',
                        help='parquet of gids whose rivers may lose water: those on the static losing list give up '
                             'min(p Q, cap) of their flow in the routing, fitted to the gauges before training '
                             '(scale.river_losses); every other river routes as before. Off when empty; packs off')
    parser.add_argument('--train-all', action='store_true',
                        help='train on every year, held-out blocks included: the production model, which then has '
                             'no held-out score of its own')
    parser.add_argument('--skip-days', action='store_true',
                        help='in training, run the MLP only on the days whose runoff reaches a training day within the '
                             'routing\'s lags; the final depths use every day')
    parser.add_argument('--save-series', action='store_true',
                        help='keep every gauge\'s daily ERA5-routed and corrected-routed discharge (series.npz)')
    parser.add_argument('--mlp-bf16', action='store_true',
                        help='run the MLP in bfloat16 on the GPU (its outputs, the routing and the loss stay float32)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps'), default='auto',
                        help='where each area trains: auto (the default) trains groups of up to 100 cells on the CPU and '
                             'larger groups on the Apple GPU (mps)')
    parser.add_argument('--giant-gpu', action='store_true',
                        help='train every level of a giant basin on the GPU, small ones included (the small-basin pool '
                             'keeps training its small groups on the CPU)')
    parser.add_argument('--pack-cells', type=int, default=0,
                        help='fit the small basins in packs of about this many ERA5 cells, each pack as one basin whose '
                             'levels batch the areas of all its basins (0: one basin per task)')
    parser.add_argument('--pack-gpu', action='store_true', help='train every level of a pack on the GPU')
    parser.add_argument('--jobs', type=int, default=30)
    parser.add_argument('--giants', type=int, default=40, help='heaviest basins run after the rest, on --giant-jobs')
    parser.add_argument('--giant-jobs', type=int, default=3, help='giant basins at once; set by memory')
    parser.add_argument('--basins', type=int, nargs='*', help='only these basin ids')
    parser.add_argument('--limit', type=int, default=0, help='only the first n basins, largest first')
    parser.add_argument('--mps-limit', type=float, default=0.15,
                        help='each worker\'s cap on GPU memory, a share of Metal\'s recommended working set')
    parser.add_argument('--max-pairs', type=int, default=20_000, help='(gauge, cell) pairs routed at once in a group')
    parser.add_argument('--max-cells', type=int, default=1_500, help='cells whose model inputs a group holds at once')
    parser.add_argument('--max-gauges', type=int, default=2_000, help='routed gauge instances a group holds at once')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    os.nice(15)
    trial_dir = TRIALS / args.trial
    (trial_dir / 'basins').mkdir(parents=True, exist_ok=True)
    # pieces split by area and main stem have responses of their own
    responses_dir = WORK / 'responses' / (args.routing + ('-splitstem' if args.split_cells else ''))
    responses_dir.mkdir(parents=True, exist_ok=True)
    options = {k: getattr(args, k) for k in ('hidden', 'steps', 'lr', 'penalty', 'patience', 'kge_weight', 'out_penalty',
                                             'event_weight', 'event_quantile',
                                             'bound', 'floor', 'base_cap', 'split_cells', 'no_merge', 'river_losses',
                                             'features', 'blend',
                                             'train_all', 'skip_days', 'save_series', 'mlp_bf16', 'device', 'giant_gpu',
                                             'pack_cells', 'pack_gpu', 'max_pairs', 'max_cells', 'max_gauges')}
    options['model'] = 'mlp'  # the one model left; production reads it from the exported parameters
    if args.river_losses:  # each basin fits and routes its own losses: no packs of basins
        args.pack_cells = 0
        options['pack_cells'] = 0
    (trial_dir / 'options.json').write_text(json.dumps({**options, 'routing': args.routing}, indent=1))

    basins = pd.read_parquet(GLOBAL / 'basins.parquet')
    if args.basins:
        basins = basins[basins['basin'].isin(args.basins)]
    if args.limit:
        basins = basins.head(args.limit)
    # the most work first so the slowest basins do not finish last; work grows with cells times gauges
    basins = basins.assign(work=basins['n_cells'] * (1 + basins['n_fitted']))
    basins = basins.sort_values('work', ascending=False)
    todo = [r for r in basins.to_dict('records') if not (trial_dir / 'basins' / str(r['basin']) / 'summary.json').exists()]
    # the giants run in a pool of their own with fewer workers, mostly on the GPU: a worker keeps the memory of the
    # largest basin it routed, so small-basin workers must not take giants. The two pools run at once, the giants
    # largest first, so the largest basin starts at the beginning instead of finishing alone at the end, and --jobs is
    # shared between them
    giant_work = basins['work'].nlargest(args.giants).min() if args.giants else np.inf
    small = [r for r in todo if r['work'] < giant_work]
    giant = sorted([r for r in todo if r['work'] >= giant_work], key=lambda r: -r['work'])
    giant_jobs = min(args.giant_jobs, args.jobs)
    together = small and giant
    phases = [('small', small, args.jobs - giant_jobs if together else args.jobs), ('giant', giant, giant_jobs)]
    if not together:
        phases.reverse()
    logger.info(f'{args.trial}: {len(todo)} of {basins.shape[0]} basins to run, '
                + ', '.join(f'{len(rs)} {name} on {jobs} processes' for name, rs, jobs in phases)
                + (', at once' if together else ', one pool after the other'))
    started = time.perf_counter()
    stages = [phases] if together else [[phase] for phase in phases]
    for stage in stages:
        stage = [(name, records, jobs) for name, records, jobs in stage if records]
        if not stage:
            continue
        pools, futures = [], {}
        try:
            for name, records, jobs in stage:
                pool = ProcessPoolExecutor(jobs, initializer=_init, initargs=(args.routing, args.mps_limit))
                pools.append(pool)
                # a giant basin's levels run one after another, most of them small: on the CPU they run single-threaded
                # while the GPU idles, so with --giant-gpu every level of a giant trains on the GPU
                pool_options = {**options, 'small_cells': 0} if name == 'giant' and args.giant_gpu else options
                if name == 'small' and args.pack_cells:  # small basins in packs, trained together on the GPU
                    pack_options = {**options, 'small_cells': 0} if args.pack_gpu else options
                    for pack in packs_of(records, args.pack_cells):
                        futures[pool.submit(_pack_task, pack, str(responses_dir), str(trial_dir / 'basins'),
                                            pack_options)] = name
                else:
                    for r in records:
                        futures[pool.submit(_task, r, str(responses_dir), str(trial_dir / 'basins'), pool_options)] = name
            counts = {name: [0, sum(1 for f, n in futures.items() if n == name)] for name, _, _ in stage}
            for future in as_completed(futures):
                name = futures[future]
                counts[name][0] += 1
                i, n = counts[name]
                message = future.result()
                if 'ERROR' in message or i % 100 == 0 or i <= 30 or name == 'giant':
                    logger.info(f'[{name} {i}/{n} {time.perf_counter() - started:.0f} s] {message}')
        finally:
            for pool in pools:
                pool.shutdown()
    merge(trial_dir)
    errors = sum(not (p.parent / 'summary.json').exists() for p in (trial_dir / 'basins').glob('*/error.txt'))
    (trial_dir / 'done.txt').write_text(f'{basins.shape[0]} basins, {errors} errors\n')
    logger.info(f'{args.trial}: done in {time.perf_counter() - started:.0f} s')


if __name__ == '__main__':
    main()

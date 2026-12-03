"""
One basin of the scaled runoff bias correction: its impulse responses from river-route's hourly kernel, the incremental
fit of its areas from upstream to downstream, and the scores of every gauge in it.

Responses. A meter of depth spread over the hours of one day in a cell reaches only the rivers it touches and the
rivers downstream of them, so each cell is routed through that closure alone: the same kernel and coefficients as the
whole basin, a fraction of the rivers. The daily mean discharge at every gauge in the closure for n_lags days is the
cell's response at that gauge, stored sparsely per gauge as the cells it sees and their responses.

Fitting. Each fitted gauge's area is the cells taking most of their volume from the rivers draining to it and to no
fitted gauge upstream; areas smaller than half a median cell merge into the area downstream. Areas are fitted in DFS
order, upstream first. While area a is fitted, the discharge its gauges receive from every cell outside it is held at
the current corrected (upstream, already fitted) or ERA5 (not yet fitted) depths, so only the area's own cells are in
the graph (scale.batched trains each level's areas at once).
"""

import json
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.fft
import torch

from rfs_calibration.runoff.routing import basin_impulse_responses

from rfs_calibration.runoff.config import DAYS, period_masks

HOUR = 3600


# ----------------------------------------------------------------------------------------------------------- inputs
@dataclass
class BasinInputs:
    """The arrays of one basin, local rows 0..n_rivers-1 in DFS order and local cells 0..n_cells-1."""

    basin: int
    network: pd.DataFrame  # the rows of the basin, its outlet's nextRiverId -1
    next_local: np.ndarray  # (rivers,) local row of each river's downstream river, -1 at the outlet
    upstream: np.ndarray  # (rivers,) upstreamCount
    indptr: np.ndarray  # (rivers + 1,) weights of each river
    cell: np.ndarray  # (weights,) local cell
    weight: np.ndarray  # (weights,) m² of the cell in the river's catchment
    cells: np.ndarray  # (cells,) global cell index
    depth: np.ndarray  # (cells, days) ERA5 daily depth, m
    gauges: pd.DataFrame  # gauges inside, with local 'lrow'
    observed: np.ndarray  # (gauges, days)
    stem: np.ndarray | None = None  # (cells,) with split cells, whether the piece drains to a main stem between gauges


def basin_inputs(record: pd.Series, network: pd.DataFrame, weights: dict, era5: np.ndarray, gauges: pd.DataFrame,
                 observed: np.ndarray, split: bool = False) -> BasinInputs:
    start, outlet = int(record['start']), int(record['outlet'])
    rows = network.iloc[start:outlet + 1].copy()
    rows.loc[rows.index[-1], 'nextRiverId'] = -1
    next_local = pd.Index(rows['riverId']).get_indexer(rows['nextRiverId'])
    indptr = weights['indptr'][start:outlet + 2] - weights['indptr'][start]
    global_cell = weights['cell'][weights['indptr'][start]:weights['indptr'][outlet + 1]]
    cells, local_cell = np.unique(global_cell, return_inverse=True)
    inside = ((gauges['row'] >= start) & (gauges['row'] <= outlet)).to_numpy()
    basin_gauges = gauges[inside].copy()
    basin_gauges['lrow'] = basin_gauges['row'] - start
    observed_here = np.asarray(observed[np.flatnonzero(inside)], dtype=np.float32)
    # a gauge whose training record is flat (a fill value, such as 1e5 every day) or whose mean discharge is
    # impossible for its area (over 1 m³/s per km², 31,500 mm a year) cannot be fitted: its KGE divides by zero
    with np.errstate(invalid='ignore', divide='ignore'):
        train_obs = observed_here[:, period_masks()['train']]
        flat = ~(np.nanstd(train_obs, axis=1) > 0)
        impossible = np.nanmean(train_obs, axis=1) / basin_gauges['model_km2'].to_numpy() > 1.0
    # a gauge needs prepare's 730 training days
    short = np.isfinite(train_obs).sum(axis=1) < 730
    basin_gauges['fitted'] = basin_gauges['fitted'].to_numpy() & ~flat & ~impossible & ~short
    depth = np.asarray(era5[cells], dtype=np.float32)
    if split:
        # split cells: each ERA5 cell cut into one piece per area its rivers belong to (an area: the rivers draining
        # to a fitted gauge and to no fitted gauge upstream of it), each piece a cell of its own with the cell's ERA5
        # depth, so that an area corrects only its own piece and no area has to serve another area's gauge
        up = rows['upstreamCount'].to_numpy()
        area_rows = np.unique(basin_gauges.loc[basin_gauges['fitted'], 'lrow'].to_numpy())
        river_area = np.full(rows.shape[0], -1)
        for a in np.argsort(up[area_rows])[::-1]:
            river_area[area_rows[a] - up[area_rows[a]]:area_rows[a] + 1] = a
        # the main stems: the rivers from each fitted gauge down to the next fitted gauge, where a reach loses what it
        # loses; pieces on them are kept apart, so that a reach loss is taken from the main stem, not from tributaries
        on_stem = np.zeros(rows.shape[0], dtype=bool)
        is_area_row = np.zeros(rows.shape[0], dtype=bool)
        is_area_row[area_rows] = True
        for r in area_rows:
            x = next_local[r]
            while x >= 0 and not is_area_row[x]:
                on_stem[x] = True
                x = next_local[x]
            if x >= 0:
                on_stem[x] = True
        river_of_weight = np.repeat(np.arange(rows.shape[0]), np.diff(indptr))
        n_keys = 2 * (area_rows.size + 1)
        key = (local_cell.astype(np.int64) * n_keys + 2 * (river_area[river_of_weight] + 1)
               + on_stem[river_of_weight])
        pieces, local_cell = np.unique(key, return_inverse=True)
        cells, depth = cells[pieces // n_keys], depth[pieces // n_keys]
        stem = (pieces % 2).astype(bool)
    return BasinInputs(
        basin=int(record['basin']), network=rows.reset_index(drop=True), next_local=next_local,
        upstream=rows['upstreamCount'].to_numpy(), indptr=indptr, cell=local_cell.astype(np.int64),
        weight=weights['weight'][weights['indptr'][start]:weights['indptr'][outlet + 1]].astype(np.float32),
        cells=cells, depth=depth, gauges=basin_gauges.reset_index(drop=True), observed=observed_here,
        stem=stem if split else None,
    )


# -------------------------------------------------------------------------------------------------------- responses
def impulse_responses(inputs: BasinInputs, n_lags: int) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """
    For every gauge, the local cells it sees and their (cells, n_lags) daily mean responses, m³/s per m of depth over a
    day, and each gauge's captured share of the volume it should receive within n_lags days: river-route's
    RoutingModel.responses, one hourly routing of a day's pulse per cell.
    """
    return basin_impulse_responses(inputs, n_lags)

def save_responses(path: Path, cells: list[np.ndarray], h: list[np.ndarray], captured: np.ndarray) -> None:
    counts = np.array([c.shape[0] for c in cells], dtype=np.int64)
    n_lags = next((x.shape[1] for x in h if x.size), 1)
    np.savez(path, counts=counts, cells=np.concatenate(cells) if cells else np.zeros(0, np.int64),
             h=np.concatenate([x for x in h if x.size]) if counts.sum() else np.zeros((0, n_lags), np.float32),
             captured=captured)


def load_responses(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    z = np.load(path)
    splits = np.cumsum(z['counts'])[:-1]
    return np.split(z['cells'], splits), np.split(z['h'], splits), z['captured']


# ------------------------------------------------------------------------------------------------------------ areas
def plan_areas(inputs: BasinInputs, min_area_cells: float = 0.5, blend: float = 0.0) -> dict:
    """Each fitted gauge's area, and the area whose model corrects each cell: the one holding the most of it. An area
    that holds the most of no cell would be corrected only by other areas' models, so with blend S > 0 each cell of
    which such an area holds at least share S mixes the models of every area holding at least S of it, by share
    renormalized to sum to 1; every other cell keeps the one model. 'blend' holds the (cell, area, share) rows."""
    gauges = inputs.gauges
    fitted = gauges['fitted'].to_numpy()
    area_rows = np.unique(gauges.loc[fitted, 'lrow'].to_numpy())
    if area_rows.size == 0:  # no gauge here can be fitted: the basin stays uncorrected, and is only scored
        return {'cell_owner': np.full(inputs.cells.shape[0], -1), 'gauge_area': np.full(gauges.shape[0], -1),
                'order': [], 'area_rows': area_rows}
    up = inputs.upstream
    n_rivers = inputs.next_local.shape[0]
    river_area = np.full(n_rivers, -1)
    for a in np.argsort(up[area_rows])[::-1]:
        river_area[area_rows[a] - up[area_rows[a]]:area_rows[a] + 1] = a
    unit = np.arange(inputs.cells.shape[0])
    n_cells, n_areas = int(unit.max()) + 1 if unit.size else 0, area_rows.shape[0]
    volume = np.zeros((n_cells, n_areas))
    river_of_weight = np.repeat(np.arange(n_rivers), np.diff(inputs.indptr))
    np.add.at(volume, (unit[inputs.cell], river_area[river_of_weight]), inputs.weight)
    owner = np.argmax(volume, axis=1)
    cell_km2 = volume.sum(axis=1) / 1e6
    owned = np.bincount(owner, weights=cell_km2, minlength=n_areas)

    def parent(a: int) -> int:
        row = area_rows[a]
        holds = (area_rows - up[area_rows] <= row) & (area_rows > row)
        return int(np.flatnonzero(holds)[np.argmin(up[area_rows[holds]])]) if holds.any() else -1

    parents = np.array([parent(a) for a in range(n_areas)])
    merged = np.arange(n_areas)
    for a in np.argsort(up[area_rows]):
        if parents[a] >= 0 and owned[a] < min_area_cells * np.median(cell_km2):
            merged[merged == a] = parents[a]
            owned[parents[a]] += owned[a]
    for a in np.argsort(up[area_rows])[::-1]:
        merged[a] = merged[merged[a]]
    cell_owner = merged[owner][unit]
    gauge_area = np.full(gauges.shape[0], -1)
    gauge_area[fitted] = merged[np.searchsorted(area_rows, gauges.loc[fitted, 'lrow'].to_numpy())]
    order = [a for a in np.argsort(area_rows) if np.any(cell_owner == a)]
    plan = {'cell_owner': cell_owner, 'gauge_area': gauge_area, 'order': order, 'area_rows': area_rows}
    if blend > 0:
        share = volume / np.maximum(volume.sum(axis=1, keepdims=True), 1e-9)
        by_area = np.zeros_like(share)
        np.add.at(by_area.T, merged, share.T)  # merged areas' shares summed into the area they joined
        without_cells = np.setdiff1d(np.unique(merged), cell_owner)
        keep = (by_area >= blend) & (by_area[:, without_cells] >= blend).any(axis=1, keepdims=True)
        keep[np.arange(n_cells), merged[owner]] = True
        by_area = np.where(keep, by_area, 0.0)
        by_area /= np.maximum(by_area.sum(axis=1, keepdims=True), 1e-12)
        c, a = np.nonzero(by_area)
        plan['blend'] = (c, a, by_area[c, a].astype(np.float32))
        plan['order'] = [x for x in np.argsort(area_rows) if np.any(a == x)]
    return plan


# ----------------------------------------------------------------------------------------------------------- models
CHUNK = 512  # cells whose response spectra are held at once, so a main-stem gauge's thousands of cells stay bounded


def spectra_of(h: np.ndarray, n_fft: int) -> np.ndarray:
    return scipy.fft.rfft(h.astype(np.float32), n=n_fft, axis=1)


def routed(h_spectra: np.ndarray, depth_spectra: np.ndarray, n_fft: int, n_days: int) -> np.ndarray:
    """(days,) the sum over cells of each cell's response convolved with its depth, from their spectra."""
    if h_spectra.shape[0] == 0:
        return np.zeros(n_days, dtype=np.float32)
    return scipy.fft.irfft((h_spectra * depth_spectra).sum(axis=0), n=n_fft)[:n_days]


def routed_cells(h: np.ndarray, depth_spectra: np.ndarray, cells: np.ndarray, n_fft: int, n_days: int) -> np.ndarray:
    """(days,) the routed discharge of the cells' responses h and the rows cells of depth_spectra, CHUNK cells at a
    time: the same sum as routed, without every cell's spectrum in memory at once."""
    if h.shape[0] == 0:
        return np.zeros(n_days, dtype=np.float32)
    spectrum = np.zeros(n_fft // 2 + 1, dtype=np.complex64)
    for start in range(0, h.shape[0], CHUNK):
        part = slice(start, start + CHUNK)
        spectrum += (spectra_of(h[part], n_fft) * depth_spectra[cells[part]]).sum(axis=0)
    return scipy.fft.irfft(spectrum, n=n_fft)[:n_days]


def score(observed: np.ndarray, simulated: np.ndarray) -> dict:
    k = np.isfinite(observed) & np.isfinite(simulated)
    o, s = observed[k], simulated[k]
    if o.size < 365 or o.mean() <= 0 or o.std() == 0 or s.std() == 0 or s.mean() <= 0:
        return {}
    r = float(np.corrcoef(o, s)[0, 1])
    beta, gamma = s.mean() / o.mean(), (s.std() / s.mean()) / (o.std() / o.mean())
    return {'n': int(o.size), 'kge': 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2), 'r': r,
            'beta': beta, 'gamma': gamma, 'nse': 1 - ((s - o) ** 2).mean() / o.var(),
            'me_n': (s.mean() - o.mean()) / o.mean(), 'rmse_n': np.sqrt(((s - o) ** 2).mean()) / o.mean()}


def score_basin(inputs: BasinInputs, responses, corrected: np.ndarray, n_fft: int,
                series: dict | None = None) -> pd.DataFrame:
    cells_of, h_of, captured = responses
    n_days = len(DAYS)
    raw_spectra = scipy.fft.rfft(inputs.depth.astype(np.float32), n=n_fft, axis=1)
    new_spectra = scipy.fft.rfft(corrected.astype(np.float32), n=n_fft, axis=1)
    rows = []
    for g in range(inputs.gauges.shape[0]):
        raw = routed_cells(h_of[g], raw_spectra, cells_of[g], n_fft, n_days)
        new = routed_cells(h_of[g], new_spectra, cells_of[g], n_fft, n_days)
        if series is not None:  # the routed discharge itself, kept for figures (scale.figures.hydrographs)
            series.setdefault('era5', []).append(raw.astype(np.float32))
            series.setdefault('corrected', []).append(new.astype(np.float32))
        for period, mask in period_masks().items():
            for label, sim in (('era5', raw), ('corrected', new)):
                s = score(inputs.observed[g, mask], sim[mask])
                if s:
                    rows.append({'gid': int(inputs.gauges['gid'].iloc[g]), 'period': period, 'runoff': label,
                                 'fitted': bool(inputs.gauges['fitted'].iloc[g]), 'captured': float(captured[g]), **s})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------- one
def basin_responses(inputs: BasinInputs, responses_path: Path):
    """The basin's impulse responses, from the cache or computed and cached."""
    if responses_path.exists():
        return load_responses(responses_path)
    n_lags = 365 if inputs.gauges['model_km2'].max() > 1e5 else 120
    responses = impulse_responses(inputs, n_lags)
    if np.nanmin(responses[2]) < 0.99 and n_lags < 730:
        responses = impulse_responses(inputs, 2 * n_lags)
    save_responses(responses_path, *responses)
    return responses


def run_basin(inputs: BasinInputs, responses_path: Path, out: Path, options: dict) -> str:
    started = time.perf_counter()
    messages = []
    log = messages.append
    responses = basin_responses(inputs, responses_path)
    t_resp = time.perf_counter() - started
    if options.get('river_losses'):  # losing rivers' losses, fitted to the gauges before training (scale.river_losses)
        from rfs_calibration.runoff.training.river_losses import fit_basin_losses, losses_of

        enabled = set(pd.read_parquet(options['river_losses'])['gid'].astype(int))
        table = fit_basin_losses(inputs, responses, enabled, options.get('train_all', False))
        out.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out / 'losses.parquet')
        if table['kept'].astype(bool).any():
            per_river, per_gauge, reaches = losses_of(table, inputs)
            options = {**options, '_river_losses': per_river, '_gauge_losses': per_gauge, '_reaches': reaches}
            river_ids = inputs.network['riverId'].to_numpy()
            gauge_of = {river: gauge for gauge, rivers in reaches.items() for river in rivers}
            pd.DataFrame([
                {'riverId': int(river_ids[river]), 'gaugeRiverId': int(river_ids[gauge_of[river]]),
                 'a': float(c[0]), 'b': float(c[1]), 'c': float(c[2]), 'cap': cap, 'share': share}
                for river, (_, cap, share, c) in sorted(per_river.items())
            ]).to_parquet(out / 'river_losses.parquet')  # the losses production routes with (export_river_losses)
    from rfs_calibration.runoff.training.batched import fit_basin_batched

    result = fit_basin_batched(inputs, responses, options, log)
    summary = write_outputs(inputs, responses, result, out, options, messages, t_resp, time.perf_counter() - started)
    return f'{inputs.basin}: {summary["n_cells"]} cells {summary["n_gauges"]} gauges {summary["seconds"]:.0f} s'


def write_outputs(inputs: BasinInputs, responses, result: dict, out: Path, options: dict, messages: list,
                  t_resp: float, seconds: float, extra: dict | None = None) -> dict:
    """Score a fitted basin and write its scores, parameters, summary and areas into out."""
    series = {}  # every gauge's routed discharge: for the event scores, and kept in series.npz with --save-series
    scores = score_basin(inputs, responses, result['corrected'], result['n_fft'], series)
    if options.get('_river_losses'):
        # with river losses the corrected flows are routed as production routes them: river-route's hourly kernel
        # over the whole basin, each losing river giving up its loss at every step
        from rfs_calibration.runoff.training.river_losses import route_exact

        flows = route_exact(inputs, result['corrected'], options['_river_losses'])
        rows = []
        for g in range(inputs.gauges.shape[0]):
            for period, mask in period_masks().items():
                sc = score(inputs.observed[g, mask], flows[g, mask])
                if sc:
                    rows.append({'gid': int(inputs.gauges['gid'].iloc[g]), 'period': period, 'runoff': 'corrected',
                                 'fitted': bool(inputs.gauges['fitted'].iloc[g]),
                                 'captured': float(responses[2][g]), **sc})
        scores = pd.concat([scores[scores['runoff'] != 'corrected'], pd.DataFrame(rows)], ignore_index=True)
        series['corrected'] = list(flows)
    if series:  # each gauge's events: days above its 90th, 95th and 99th percentile (scale.event_scores)
        from rfs_calibration.runoff.evaluate.event_scores import gauge_counts

        events = []
        for g in range(inputs.gauges.shape[0]):
            events += gauge_counts(int(inputs.gauges['gid'].iloc[g]), inputs.observed[g].astype(np.float64),
                                   {'era5': series['era5'][g], 'corrected': series['corrected'][g]})
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(events).to_parquet(out / 'events.parquet')
    if series and options.get('save_series'):  # every gauge's daily ERA5-routed and corrected-routed discharge, m³/s
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / 'series.npz', gid=inputs.gauges['gid'].to_numpy(), era5=np.stack(series['era5']),
                 corrected=np.stack(series['corrected']))
    scores.insert(0, 'basin', inputs.basin)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / 'scores.parquet')
    # every cell's (area, share) pairs: the area holding the most of it, or with --blend the areas it mixes
    plan = result['plan']
    n_cells = inputs.cells.shape[0]
    pair_cell, pair_area, pair_share = plan.get('blend') or (np.arange(n_cells), plan['cell_owner'], np.ones(n_cells))
    kept = np.isin(pair_area, list(result['params']))
    fitted_cells = np.zeros(n_cells, dtype=bool)
    fitted_cells[pair_cell[kept]] = True
    pair_cell, pair_area, pair_share = pair_cell[kept], pair_area[kept], pair_share[kept]
    order = np.argsort(pair_cell, kind='stable')
    pair_cell, pair_area, pair_share = pair_cell[order], pair_area[order], pair_share[order]
    keys = sorted(result['params'][pair_area[0]]['export']) if pair_area.size else []
    arrays = {f'p_{k}': np.stack([result['params'][a]['export'][k] for a in pair_area]) for k in keys}
    volume = inputs.weight.astype(np.float64)
    cell_volume = np.bincount(inputs.cell, weights=volume, minlength=n_cells)
    np.savez(out / 'params.npz', cells=inputs.cells[fitted_cells], mu=result['mu'][fitted_cells],
             cell_km2=cell_volume[fitted_cells] / 1e6, pair_cell=np.cumsum(fitted_cells)[pair_cell] - 1,
             pair_share=pair_share.astype(np.float32), model=np.array(options['model']), **arrays)
    train = period_masks()['train']
    summary = {
        'basin': inputs.basin, 'n_rivers': int(inputs.next_local.shape[0]), 'n_cells': int(inputs.cells.shape[0]),
        'n_gauges': int(inputs.gauges.shape[0]), 'n_areas': len(result['plan']['order']),
        'captured_min': float(np.nanmin(responses[2])) if responses[2].size else None,
        'volume_factor': float((result['corrected'][:, train] * cell_volume[:, None]).sum() /
                               (inputs.depth[:, train] * cell_volume[:, None]).sum()),
        'seconds_responses': t_resp, 'seconds': seconds, 'log': messages,
        # the worker's peak resident memory so far (bytes on macOS) and the GPU memory the driver holds now
        'max_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
        'mps_gb': torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else 0.0,
        **(extra or {}),
    }
    (out / 'summary.json').write_text(json.dumps(summary))
    # each area's training-mean runoff in m³/s: ERA5's and the corrected
    owner, gauge_area = plan['cell_owner'], plan['gauge_area']
    flow = lambda d: d[:, train].mean(axis=1, dtype=np.float64) * cell_volume / 86400
    era5_q, corr_q = flow(inputs.depth), flow(result['corrected'])
    areas = [{'basin': inputs.basin, 'area': int(a), 'gids': inputs.gauges['gid'].to_numpy()[gauge_area == a].tolist(),
              'cells': int((owner == a).sum()), 'km2': float(cell_volume[owner == a].sum() / 1e6),
              'era5_m3s': float(era5_q[owner == a].sum()), 'corrected_m3s': float(corr_q[owner == a].sum()),
              **{f'loss_step{s}': v for s, v in result['params'].get(a, {}).get('curve', {}).items()}}
             for a in result['plan']['order']]
    pd.DataFrame(areas).to_parquet(out / 'areas.parquet')
    return summary


# ------------------------------------------------------------------------------------------------------------ packs
def concat_inputs(parts: list[BasinInputs]) -> tuple[BasinInputs, list[dict]]:
    """Several basins as one: their rivers, cells, weights and gauges side by side, indices offset. Their areas never
    interact, so fitting the pack level by level fits each basin as alone, with each level's areas batched together.
    Also returns each basin's slices, to split the result back."""
    rows = cells = weights = gauges = 0
    slices = []
    for b in parts:
        slices.append({'rows': slice(rows, rows + b.next_local.shape[0]), 'cells': slice(cells, cells + b.cells.shape[0]),
                       'gauges': slice(gauges, gauges + b.gauges.shape[0]), 'row0': rows, 'cell0': cells,
                       'weight0': weights})
        rows += b.next_local.shape[0]
        cells += b.cells.shape[0]
        weights += b.weight.shape[0]
        gauges += b.gauges.shape[0]
    g = pd.concat([b.gauges.assign(lrow=b.gauges['lrow'] + s['row0'], pack_basin=b.basin)
                   for b, s in zip(parts, slices)], ignore_index=True)
    stem = None if any(b.stem is None for b in parts) else np.concatenate([b.stem for b in parts])
    pack = BasinInputs(
        basin=-1, network=pd.concat([b.network for b in parts], ignore_index=True),
        next_local=np.concatenate([np.where(b.next_local >= 0, b.next_local + s['row0'], -1)
                                   for b, s in zip(parts, slices)]),
        upstream=np.concatenate([b.upstream for b in parts]),
        indptr=np.concatenate([b.indptr[:-1] + s['weight0'] for b, s in zip(parts, slices)] + [[weights]]),
        cell=np.concatenate([b.cell + s['cell0'] for b, s in zip(parts, slices)]),
        weight=np.concatenate([b.weight for b in parts]), cells=np.concatenate([b.cells for b in parts]),
        depth=np.concatenate([b.depth for b in parts]), gauges=g,
        observed=np.concatenate([b.observed for b in parts]), stem=stem)
    return pack, slices


def concat_responses(parts: list, slices: list[dict]):
    """The pack's responses: each basin's cells offset, and every response padded to the longest lag in the pack."""
    n_lags = max((x.shape[1] for r in parts for x in r[1] if x.size), default=1)
    cells_of, h_of = [], []
    for (c, h, _), s in zip(parts, slices):
        cells_of += [x + s['cell0'] for x in c]
        h_of += [np.pad(x, ((0, 0), (0, n_lags - x.shape[1]))) if x.size else np.zeros((0, n_lags), np.float32)
                 for x in h]
    return cells_of, h_of, np.concatenate([r[2] for r in parts])


def run_pack(parts: list[BasinInputs], responses_paths: list[Path], outs: list[Path], options: dict) -> str:
    """Fit several small basins as one pack and write each basin's outputs as run_basin does."""
    from rfs_calibration.runoff.training.batched import fit_basin_batched

    started = time.perf_counter()
    responses = [basin_responses(b, p) for b, p in zip(parts, responses_paths)]
    t_resp = time.perf_counter() - started
    pack, slices = concat_inputs(parts)
    messages = []
    result = fit_basin_batched(pack, concat_responses(responses, slices), options, messages.append)
    seconds = (time.perf_counter() - started) / len(parts)  # the pack's time, shared out
    plan = result['plan']
    for b, r, s, out in zip(parts, responses, slices, outs):
        mine = {'plan': {'cell_owner': plan['cell_owner'][s['cells']], 'gauge_area': plan['gauge_area'][s['gauges']],
                         'order': [a for a in plan['order'] if np.any(plan['cell_owner'][s['cells']] == a)]},
                'params': result['params'], 'corrected': result['corrected'][s['cells']],
                'mu': result['mu'][s['cells']], 'n_fft': result['n_fft']}
        if 'blend' in plan:  # the basin's (cell, area, share) pairs, its cells counted from its own first
            c, a, w = plan['blend']
            inside = (c >= s['cells'].start) & (c < s['cells'].stop)
            mine['plan']['blend'] = (c[inside] - s['cells'].start, a[inside], w[inside])
        write_outputs(b, r, mine, out, options, messages, t_resp / len(parts), seconds,
                      {'pack_basins': len(parts), 'pack_cells': int(pack.cells.shape[0])})
    return (f'pack of {len(parts)} basins: {pack.cells.shape[0]} cells {pack.gauges.shape[0]} gauges '
            f'{time.perf_counter() - started:.0f} s')

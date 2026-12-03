"""
A basin's routing: the impulse responses of its gauges to its cells, the discharge they give as a convolution, and the
exact hourly routing with losing rivers.

The routing is linear in the runoff, so a gauge's daily discharge is the sum over the cells upstream of it of the cell's
daily depth convolved with the cell's response at the gauge: the daily mean discharge one meter of depth over one day
in the cell gives the gauge on each following day. Each cell's response comes from routing that day's pulse hourly
through the rivers below the cell with river-route's kernel (routing.RoutingModel.responses). Training convolves with
the responses (by FFT), which is what makes it fast; scoring with river losses routes hourly instead (route_exact).

The responses depend only on the network and the cells, so each basin's are cached in paths.responses(split_cells).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.fft
from river_route.network import Network

from rfs_calibration.runoff.basins import BasinInputs
from rfs_calibration.runoff.config import DAYS
from rfs_calibration.runoff.routing import RiverLosses, RoutingModel, RunoffArray

HOUR = 3600
CHUNK = 512  # cells whose response spectra are held at once, so a main stem's thousands of cells stay bounded


def gauge_river_ids(inputs: BasinInputs, gauges=None) -> np.ndarray:
    """The riverId of each gauge of a basin, or of the gauges given by position."""
    lrow = inputs.gauges['lrow'].to_numpy()
    return inputs.network['riverId'].to_numpy()[lrow if gauges is None else lrow[np.asarray(gauges)]]


def runoff_array(inputs: BasinInputs, depth: np.ndarray | None = None, dates: np.ndarray | None = None) -> RunoffArray:
    """A basin's weights as a RunoffArray, with the depths given, or two empty steps when only its weights are read."""
    if depth is None:
        depth = np.zeros((inputs.depth.shape[0], 2), dtype=np.float32)
        dates = np.array(['2000-01-01T00', '2000-01-01T01'], dtype='datetime64[s]')
    return RunoffArray(depth, dates, np.asarray(inputs.indptr, dtype=np.int64), np.asarray(inputs.cell, dtype=np.int64),
                       inputs.weight, inputs.network['riverId'].to_numpy())


def routing_model(inputs: BasinInputs, losses: dict | None = None) -> RoutingModel:
    """The RoutingModel of a basin's network, with its losing rivers ({river row: (p, cap, share, (a, b, c))})."""
    river_losses = None
    if losses:
        rows = sorted(losses)
        river_losses = RiverLosses(inputs.network['riverId'].to_numpy()[rows],
                                   np.array([losses[r][3] for r in rows], dtype=np.float64),
                                   np.array([losses[r][1] for r in rows], dtype=np.float64),
                                   np.array([losses[r][2] for r in rows], dtype=np.float64))
    return RoutingModel(Network(inputs.network), river_losses)


def impulse_responses(inputs: BasinInputs, cache: Path) -> tuple[list, list, np.ndarray]:
    """
    For every gauge, the cells it sees, their (cells, n_lags) responses in m³/s per m of depth over a day, and the share
    of its cells' water it receives within n_lags days; cached in cache/<basin>.npz. n_lags is 120 days, 365 in a basin
    over 100,000 km², doubled when a gauge receives under 99% of its water within them.
    """
    path = cache / f'{inputs.basin}.npz'
    if path.exists():
        z = np.load(path)
        splits = np.cumsum(z['counts'])[:-1]
        return np.split(z['cells'], splits), np.split(z['h'], splits), z['captured']
    n_lags = 365 if inputs.gauges['model_km2'].max() > 1e5 else 120
    model = routing_model(inputs)
    found = model.responses(runoff_array(inputs), gauge_river_ids(inputs), n_lags, dt=HOUR)
    if np.nanmin(found.captured) < 0.99 and n_lags < 730:
        n_lags *= 2
        found = model.responses(runoff_array(inputs), gauge_river_ids(inputs), n_lags, dt=HOUR)
    cells, h, captured = found
    counts = np.array([c.shape[0] for c in cells], dtype=np.int64)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, counts=counts, cells=np.concatenate(cells) if cells else np.zeros(0, np.int64),
             h=np.concatenate([x for x in h if x.size]) if counts.sum() else np.zeros((0, n_lags), np.float32),
             captured=captured)
    return cells, h, captured


def point_responses(inputs: BasinInputs, rows: list[int], n_lags: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """For each river row r, the gauges downstream of it and their (gauges, n_lags) daily responses to water taken from
    r's outflow: a meter a day over one m² entering the river below r, routed as a cell's runoff is."""
    points = [int(r) for r in rows if int(inputs.next_local[int(r)]) >= 0]
    if not points:
        return {}
    below = np.array([int(inputs.next_local[r]) for r in points])
    counts = np.bincount(below, minlength=inputs.network.shape[0])
    weights = RunoffArray(
        np.zeros((len(points), 2), dtype=np.float32),
        np.array(['2000-01-01T00', '2000-01-01T01'], dtype='datetime64[s]'),
        np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        np.argsort(below, kind='stable').astype(np.int64),
        np.ones(len(points), dtype=np.float32),
        inputs.network['riverId'].to_numpy(),
    )
    found = routing_model(inputs).responses(weights, gauge_river_ids(inputs), n_lags, dt=HOUR)
    gauges_of: dict[int, list[int]] = {}
    series_of: dict[int, list[np.ndarray]] = {}
    for g, (cells, h) in enumerate(zip(found.cells, found.responses, strict=True)):
        for c, response in zip(cells, h, strict=True):
            gauges_of.setdefault(int(c), []).append(g)
            series_of.setdefault(int(c), []).append(response)
    return {points[c]: (np.array(gauges_of[c], dtype=np.int64), np.array(series_of[c], dtype=np.float32))
            for c in sorted(gauges_of)}


def spectra_of(h: np.ndarray, n_fft: int) -> np.ndarray:
    return scipy.fft.rfft(h.astype(np.float32), n=n_fft, axis=1)


def routed_cells(h: np.ndarray, depth_spectra: np.ndarray, cells: np.ndarray, n_fft: int, n_days: int) -> np.ndarray:
    """(days,) a gauge's discharge from the cells of its responses h: the sum of each response convolved with the
    cell's depth (rows cells of depth_spectra), CHUNK cells at a time."""
    if h.shape[0] == 0:
        return np.zeros(n_days, dtype=np.float32)
    spectrum = np.zeros(n_fft // 2 + 1, dtype=np.complex64)
    for start in range(0, h.shape[0], CHUNK):
        part = slice(start, start + CHUNK)
        spectrum += (spectra_of(h[part], n_fft) * depth_spectra[cells[part]]).sum(axis=0)
    return scipy.fft.irfft(spectrum, n=n_fft)[:n_days]


def route_exact(inputs: BasinInputs, depth: np.ndarray, losses: dict, gauges: list | None = None) -> np.ndarray:
    """
    (gauges, days) daily mean discharge at every gauge from routing the (cells, days) daily depths, spread evenly over
    each day's hours, through the whole basin hourly, each losing river giving up its loss at every step; a year at a
    time from empty channels in 1950, the channels carried over. With gauges, only the rivers upstream of those gauges
    are routed and the other gauges' rows are left at zero.
    """
    model = routing_model(inputs, losses)
    river_ids = gauge_river_ids(inputs)
    if gauges is not None:
        model = model.subset(gauge_river_ids(inputs, gauges))
    kept = np.flatnonzero(np.isin(river_ids, model.network.river_ids))
    rows = pd.Index(model.network.river_ids).get_indexer(river_ids[kept])
    out = np.zeros((river_ids.shape[0], len(DAYS)), dtype=np.float32)
    year = DAYS.year.to_numpy()
    state = None
    for first in range(int(year[0]), int(year[-1]) + 1):
        at = np.flatnonzero(year == first)
        hours = pd.date_range(DAYS[at[0]], periods=at.size * 24, freq='h').to_numpy()
        hourly = np.ascontiguousarray(np.repeat(np.asarray(depth[:, at], dtype=np.float32) / 24, 24, axis=1))
        runoff = runoff_array(inputs, hourly, hours)
        if gauges is not None:
            runoff = runoff.subset(model.network.river_ids)
        routed = model.route(runoff, state, model.network.river_ids[rows])
        state = routed.state
        out[kept[:, None], at[None, :]] = routed.discharge
    return out

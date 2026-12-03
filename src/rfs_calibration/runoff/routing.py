"""
Routing for the runoff correction: a basin's RoutingModel (rfs_calibration.runoff.routing_model, built on river-route's kernels), its
impulse responses to its cells and to water taken from a river, and its exact hourly routing with losing rivers.

The prototype built river-route's kernel arrays by hand in five places (scale/basin.py, scale/river_losses.py twice,
forecasts/ecmwf/hindcast.py, responses.py). They are these functions now, and the routing they give is the kernel's
own: impulse responses are identical, and flows match to float32 rounding. One thing differs on purpose: river-route 4
takes a losing river's loss from the discharge each span starts with too, so a period routes the same however it is
split into spans, where the prototype's route_exact did not at the start of each block of years.
"""

import numpy as np
import pandas as pd
import river_route as rr

from rfs_calibration.runoff.routing_model import RiverLosses, RoutingModel, RunoffArray

__all__ = [
    'CONFIGS',
    'HOUR',
    'basin_impulse_responses',
    'gauge_river_ids',
    'hourly_runoff',
    'model_of',
    'point_responses',
    'river_losses_of',
    'route_exact',
    'weights_of',
]

HOUR = 3600
DAY = 86400
# the routing every trial of the prototype used: each river at its own valid step, sub-reaches and subcycles
CONFIGS = rr.Configs(dt_routing='auto', use_subreaches=True, use_subcycles=True, invalid_coefficients='log')
KERNEL = 'numba'


def river_losses_of(losses: dict | None, inputs) -> RiverLosses | None:
    """
    River-route's RiverLosses of a basin's losses, {river row: (p (days,), cap, w, coefficients (3,))} as
    training.river_losses.losses_of gives them: each river gives up 1 - (1 - p)^w of its flow, at most w cap.
    """
    if not losses:
        return None
    rows = sorted(losses)
    river_ids = inputs.network['riverId'].to_numpy()[rows]
    coefficients = np.array([losses[r][3] for r in rows], dtype=np.float64)
    cap = np.array([losses[r][1] for r in rows], dtype=np.float64)
    exponent = np.array([losses[r][2] for r in rows], dtype=np.float64)
    return RiverLosses(river_ids, coefficients, cap, exponent)


def model_of(inputs, losses: dict | None = None) -> RoutingModel:
    """The RoutingModel of a basin's network, with its losing rivers."""
    return RoutingModel(
        rr.Network(inputs.network), CONFIGS, river_losses=river_losses_of(losses, inputs), kernel=KERNEL
    )


def gauge_river_ids(inputs, gauges=None) -> np.ndarray:
    """The riverId of each gauge of a basin, or of the gauges given by position."""
    lrow = inputs.gauges['lrow'].to_numpy()
    if gauges is not None:
        lrow = lrow[np.asarray(gauges)]
    return inputs.network['riverId'].to_numpy()[lrow]


def weights_of(inputs, depth: np.ndarray | None = None, dates: np.ndarray | None = None) -> RunoffArray:
    """A basin's runoff weights as a RunoffArray, holding the depths given, or none when only its weights are read."""
    n_cells = int(inputs.depth.shape[0]) if depth is None else int(depth.shape[0])
    if depth is None:
        depth = np.zeros((n_cells, 2), dtype=np.float32)
        dates = np.array(['2000-01-01T00', '2000-01-01T01'], dtype='datetime64[s]')
    return RunoffArray(
        depth,
        dates,
        np.asarray(inputs.indptr, dtype=np.int64),
        np.asarray(inputs.cell, dtype=np.int64),
        np.asarray(inputs.weight, dtype=np.float32),
        inputs.network['riverId'].to_numpy(),
    )


def basin_impulse_responses(inputs, n_lags: int) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """For every gauge, the local cells it sees and their (cells, n_lags) daily mean responses, m³/s per m of depth
    over a day, and each gauge's captured share of the volume it should receive within n_lags days."""
    responses = model_of(inputs).responses(weights_of(inputs), gauge_river_ids(inputs), n_lags, dt=HOUR)
    return responses.cells, responses.responses, responses.captured


def point_responses(inputs, rows: list[int], n_lags: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """For each river row r, the gauges downstream of it and their (gauges, n_lags) daily responses to water taken
    from r's outflow: a meter a day over one m² entering the river below r, routed as a cell's runoff is."""
    points = [int(r) for r in rows if int(inputs.next_local[int(r)]) >= 0]
    if not points:
        return {}
    n_rivers = inputs.network.shape[0]
    below = np.array([int(inputs.next_local[r]) for r in points])
    # one cell per point, read with a weight of 1 m² by the river below it
    order = np.argsort(below, kind='stable')
    counts = np.bincount(below, minlength=n_rivers)
    indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    weights = RunoffArray(
        np.zeros((len(points), 2), dtype=np.float32),
        np.array(['2000-01-01T00', '2000-01-01T01'], dtype='datetime64[s]'),
        indptr,
        order.astype(np.int64),
        np.ones(len(points), dtype=np.float32),
        inputs.network['riverId'].to_numpy(),
    )
    responses = model_of(inputs).responses(weights, gauge_river_ids(inputs), n_lags, dt=HOUR)
    gauges_of: dict[int, list[int]] = {}
    series_of: dict[int, list[np.ndarray]] = {}
    for g, (cells, h) in enumerate(zip(responses.cells, responses.responses, strict=True)):
        for c, response in zip(cells, h, strict=True):
            gauges_of.setdefault(int(c), []).append(g)
            series_of.setdefault(int(c), []).append(response)
    return {
        points[c]: (np.array(gauges_of[c], dtype=np.int64), np.array(series_of[c], dtype=np.float32))
        for c in sorted(gauges_of)
    }


def hourly_runoff(inputs, daily_depth: np.ndarray, days: pd.DatetimeIndex) -> RunoffArray:
    """(cells, days) daily depths spread evenly over each day's hours, as a RunoffArray of the basin's weights."""
    hours = pd.date_range(days[0], periods=len(days) * 24, freq='h').to_numpy()
    depth = np.ascontiguousarray(np.repeat(np.asarray(daily_depth, dtype=np.float32) / 24, 24, axis=1))
    return weights_of(inputs, depth, hours)


def route_exact(
    inputs,
    depth: np.ndarray,
    losses: dict,
    years: int = 1,
    span: tuple | None = None,
    gauges: list | None = None,
    *,
    days: pd.DatetimeIndex | None = None,
) -> np.ndarray:
    """
    (gauges, days) daily mean discharge at every gauge from routing the (cells, days) daily depths through the whole
    basin hourly, each losing river giving up min(share Q, cap) of its outflow at every step. Routed `years` years at a
    time from empty channels at the start of the span, the channel carried over. With gauges, only the rivers upstream
    of those gauges are routed, and the other gauges' rows are left at zero.
    """
    if days is None:
        from rfs_calibration.runoff.config import DAYS as days
    model = model_of(inputs, losses)
    river_ids = gauge_river_ids(inputs)
    if gauges is not None:
        model = model.subset(gauge_river_ids(inputs, gauges))
    kept = np.flatnonzero(np.isin(river_ids, model.network.river_ids))
    rows = pd.Index(model.network.river_ids).get_indexer(river_ids[kept])
    out = np.zeros((river_ids.shape[0], len(days)), dtype=np.float32)
    year = days.year.to_numpy()
    state = None
    first_year, stop_year = span or (int(year[0]), int(year[-1]) + 1)
    for first in range(first_year, stop_year, years):
        at = np.flatnonzero((year >= first) & (year < first + years))
        if at.size == 0:
            continue
        runoff = hourly_runoff(inputs, depth[:, at], days[at])
        if gauges is not None:
            runoff = runoff.subset(model.network.river_ids)
        routed = model.route(runoff, state, rivers=model.network.river_ids[rows], daily=True)
        state = routed.state
        out[kept[:, None], at[None, :]] = routed.discharge
    return out

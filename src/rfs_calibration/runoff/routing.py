"""
River-route's Muskingum routing over runoff held in memory, which training needs and river-route, routing forcing
files, does not provide:

    RunoffArray    a period's runoff as arrays: the depths of the grid cells, and the volume a meter of depth in each
                   cell gives each river
    RiverLosses    losing rivers, each giving up a seasonal share of its outflow, up to a cap, at every step
    RoutingModel   a network routed over a RunoffArray from a channel state, and the impulse responses of gauges to
                   cells, each cell's water routed alone through the rivers below it

It calls river-route's kernels (river_route.kernels, river_route.router.static_muskingum) directly, so its flows are
river-route's own.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
from river_route import kernels
from river_route.configs import Configs
from river_route.forcings.bases import GridCellRunoff
from river_route.kernels import KernelNetwork
from river_route.network import Network
from river_route.router import static_muskingum
from river_route.router.static_muskingum import Coefficients

DAY = 86400
# each river at its own valid step, with sub-reaches and subcycles
CONFIGS = Configs(dt_routing='auto', use_subreaches=True, use_subcycles=True, invalid_coefficients='log')
KERNEL = 'numba'


@dataclass(eq=False)
class RunoffArray:
    """The runoff of a period held in memory, and the weights that give each river its volume from it."""

    depth: np.ndarray  # (cells, steps) runoff depths, m
    dates: np.ndarray  # (steps,) the time of each step
    indptr: np.ndarray  # (rivers + 1,) each river's first weight
    cell: np.ndarray  # (weights,) the row of depth each weight reads
    weight: np.ndarray  # (weights,) the volume, m³, a meter of depth in the cell gives the river
    river_ids: np.ndarray  # (rivers,) in network order

    def __post_init__(self) -> None:
        self.depth = np.ascontiguousarray(self.depth, dtype=np.float32)
        self.dates = np.asarray(self.dates).astype('datetime64[s]')
        self.weight = np.asarray(self.weight, dtype=np.float32)

    @property
    def n_steps(self) -> int:
        return int(self.dates.shape[0])

    @property
    def dt(self) -> int:
        """The runoff step, in seconds."""
        steps = np.diff(self.dates).astype('timedelta64[s]').astype(np.int64)
        if steps.size == 0 or np.any(steps != steps[0]):
            raise ValueError('runoff must have two or more steps, evenly spaced')
        return int(steps[0])

    def forcing(self) -> GridCellRunoff:
        return GridCellRunoff(self.depth, self.indptr, self.cell, self.weight, self.river_ids)

    def subset(self, river_ids: np.ndarray) -> Self:
        """The runoff of some of the rivers, in the order given, holding only the cells their weights read."""
        rows = pd.Index(self.river_ids).get_indexer(np.asarray(river_ids))
        counts = np.diff(self.indptr)[rows]
        indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        take = np.repeat(self.indptr[rows] - indptr[:-1], counts) + np.arange(indptr[-1])
        cells, cell = np.unique(self.cell[take], return_inverse=True)
        fewer = cells.shape[0] < self.depth.shape[0]
        return replace(self, depth=self.depth[cells] if fewer else self.depth, indptr=indptr,
                       cell=cell.astype(np.int64) if fewer else self.cell[take], weight=self.weight[take],
                       river_ids=np.asarray(river_ids, dtype=np.int64))


@dataclass(frozen=True, eq=False)
class RiverLosses:
    """
    Rivers that lose water: each gives up L = min(s(t) Q, exponent cap) of the outflow Q at its outlet in every step,

        p(t) = 1 / (1 + exp(-(a + b cos(2π doy / 365.25) + c sin(2π doy / 365.25))))
        s(t) = 1 - (1 - p(t)) ** exponent

    where exponent is the river's share of its losing reach (river_losses.losses_of).
    """

    river_ids: np.ndarray  # (n,)
    coefficients: np.ndarray  # (n, 3) a, b, c
    cap: np.ndarray  # (n,) m³/s
    exponent: np.ndarray  # (n,)

    def share(self, dates: np.ndarray) -> np.ndarray:
        """(n, steps) the share of each losing river's outflow lost in each step."""
        year = 2 * np.pi * pd.DatetimeIndex(np.asarray(dates)).dayofyear.to_numpy() / 365.25
        p = 1 / (1 + np.exp(-(self.coefficients @ np.stack([np.ones(year.shape[0]), np.cos(year), np.sin(year)]))))
        exponent = self.exponent[:, None]
        return np.where(exponent == 1, p, 1 - (1 - p) ** exponent)

    def rows_in(self, network: Network) -> tuple[np.ndarray, np.ndarray]:
        """The network row of each losing river in the network, and its position in these losses."""
        rows = pd.Index(network.river_ids).get_indexer(self.river_ids)
        inside = np.flatnonzero(rows >= 0)
        order = np.argsort(rows[inside], kind='stable')
        return rows[inside][order], inside[order]


class Routed(NamedTuple):
    discharge: np.ndarray  # (rivers, days) daily mean m³/s of the rivers asked for
    state: np.ndarray  # the channel state at the end, one value per sub-reach


class Responses(NamedTuple):
    """For each gauge, the cells it receives water from and the daily mean discharge, m³/s, a meter of depth over one
    day in the cell gives it on each of n_lags days; with linear routing a gauge's discharge is the sum over its cells
    of their depths convolved with these."""

    cells: list[np.ndarray]
    responses: list[np.ndarray]  # (cells, n_lags) each
    captured: np.ndarray  # (gauges,) the share of its cells' water each gauge receives within n_lags days


class RoutingModel:
    """A network routed over runoff held in memory, its coefficients for each runoff step prepared once."""

    def __init__(self, network: Network, river_losses: RiverLosses | None = None) -> None:
        self.network = network
        self.river_losses = river_losses
        self.kernel = kernels.choose_kernel(KERNEL)
        self._coefficients: dict[int, Coefficients] = {}

    def subset(self, outlets: np.ndarray) -> Self:
        """The model of the rivers upstream of any of the outlets, the outlets included, in network order."""
        table = self.network._df
        targets = pd.Index(self.network.river_ids).get_indexer(np.unique(np.asarray(outlets)))
        counts = self.network.upstream_counts
        edges = np.zeros(table.shape[0] + 1, dtype=np.int64)
        np.add.at(edges, targets - counts[targets], 1)
        np.add.at(edges, targets + 1, -1)
        subset = table[np.cumsum(edges[:-1]) > 0].copy()
        subset.loc[~subset['nextRiverId'].isin(subset['riverId']), 'nextRiverId'] = -1
        return type(self)(Network(subset.reset_index(drop=True)), self.river_losses)

    def coefficients(self, dt_runoff: int) -> Coefficients:
        if dt_runoff not in self._coefficients:
            self._coefficients[dt_runoff] = static_muskingum.prepare_routing(self.network, CONFIGS, dt_runoff, None)
        return self._coefficients[dt_runoff]

    def route(self, runoff: RunoffArray, state: np.ndarray | None, rivers: np.ndarray) -> Routed:
        """The daily mean discharge of the rivers asked for, routed from a channel state (empty when None)."""
        dt = runoff.dt
        coefficients = self.coefficients(dt)
        n_sub_reaches = int(coefficients.sub_reach_starts[-1])
        channel = np.zeros(n_sub_reaches, np.float32) if state is None else np.array(state, np.float32, copy=True)
        rows = pd.Index(self.network.river_ids).get_indexer(np.asarray(rivers))
        discharge = np.zeros((self.network.size, runoff.n_steps + 1), dtype=np.float32)
        if self.river_losses is None:
            kernels.route_region(self.kernel, self.network, coefficients, channel, discharge, runoff.forcing(), None, 1)
        else:
            route_losing(self.kernel, self.network, coefficients, channel, discharge, runoff.forcing(),
                         self.river_losses, runoff.dates)
        _, day_of_step = np.unique(runoff.dates.astype('datetime64[D]'), return_inverse=True)
        day_starts = np.flatnonzero(np.concatenate(([True], np.diff(day_of_step) > 0)))
        totals = np.add.reduceat(discharge[rows, 1:], day_starts, axis=1, dtype=np.float64)
        return Routed((totals / np.bincount(day_of_step)).astype(np.float32), channel)

    def responses(self, runoff: RunoffArray, gauges: np.ndarray, n_lags: int, dt: int = 3600) -> Responses:
        """
        The daily impulse responses of gauges (riverIds) to the cells of the runoff's weights: each cell's water routed
        through the rivers downstream of the rivers it touches, one routing per cell, as a meter of depth spread evenly
        over one day of steps of dt seconds.
        """
        network, coefficients = self.network, self.coefficients(dt)
        steps_per_day = DAY // dt
        n_rivers, n_cells = network.size, runoff.depth.shape[0]
        downstream = network.downstream_indices.astype(np.int64)
        upstream = network.upstream_counts.astype(np.int64)
        sub_reach_starts = coefficients.sub_reach_starts.astype(np.int64)
        gauge_rows = pd.Index(network.river_ids).get_indexer(np.asarray(gauges))
        river_of_weight = np.repeat(np.arange(n_rivers), np.diff(runoff.indptr))
        order = np.argsort(runoff.cell, kind='stable')
        cell_starts = np.searchsorted(runoff.cell[order], np.arange(n_cells + 1))
        gauges_of_row: dict[int, list[int]] = {}
        for g, row in enumerate(gauge_rows):
            gauges_of_row.setdefault(int(row), []).append(g)
        cells_of: list[list[int]] = [[] for _ in gauge_rows]
        responses_of: list[list[np.ndarray]] = [[] for _ in gauge_rows]
        expected, got = np.zeros(gauge_rows.shape[0]), np.zeros(gauge_rows.shape[0])
        visited = np.full(n_rivers, -1, dtype=np.int64)
        n_steps = n_lags * steps_per_day
        pulse = np.zeros((1, n_steps), dtype=np.float32)
        pulse[0, :steps_per_day] = 1 / steps_per_day
        for c in range(n_cells):
            entries = order[cell_starts[c]:cell_starts[c + 1]]
            touched = river_of_weight[entries]
            closure = []
            for r in touched:  # walk downstream until reaching a river this cell's closure already holds
                while r >= 0 and visited[r] != c:
                    visited[r] = c
                    closure.append(r)
                    r = downstream[r]
            closure = np.sort(np.array(closure, dtype=np.int64))
            gauged = [r for r in closure if int(r) in gauges_of_row]
            if not gauged:
                continue
            kernel_network, position = _closure_network(closure, downstream, sub_reach_starts, coefficients, n_rivers)
            weight_of = np.zeros(closure.shape[0], dtype=np.float32)
            np.add.at(weight_of, position[touched], runoff.weight[entries])
            has_weight = weight_of > 0
            kernel_network = replace(
                kernel_network,
                weight_starts=np.concatenate([[0], np.cumsum(has_weight)]).astype(np.int32),
                weight_cells=np.zeros(int(has_weight.sum()), dtype=np.int32),
                weights=weight_of[has_weight],
            )
            channel = np.zeros(int(kernel_network.sub_reach_starts[-1]), dtype=np.float32)
            discharge = np.zeros((closure.shape[0], n_steps + 1), dtype=np.float32)
            blocks = np.array([0], dtype=np.int32), np.array([closure.shape[0]], dtype=np.int32)
            kernels.route(self.kernel, kernel_network, pulse, n_steps, *blocks, channel, discharge)
            for row in gauged:
                daily = discharge[position[row], 1:].reshape(n_lags, steps_per_day).mean(axis=1)
                inside = (touched >= row - upstream[row]) & (touched <= row)
                volume = float(runoff.weight[entries][inside].sum())
                for g in gauges_of_row[int(row)]:
                    cells_of[g].append(c)
                    responses_of[g].append(daily)
                    expected[g] += volume
                    got[g] += float(daily.sum(dtype=np.float64)) * DAY
        with np.errstate(invalid='ignore', divide='ignore'):
            captured = got / expected
        return Responses([np.array(c, dtype=np.int64) for c in cells_of],
                         [np.array(h, dtype=np.float32).reshape(len(h), n_lags) for h in responses_of], captured)


def _closure_network(closure: np.ndarray, downstream: np.ndarray, sub_reach_starts: np.ndarray,
                     coefficients: Coefficients, n_rivers: int) -> tuple[KernelNetwork, np.ndarray]:
    """The kernel network of some rivers of a network, each draining to the next of them downstream, with no weights,
    and the position of every network row among them, -1 for rows not in it."""
    position = np.full(n_rivers, -1, dtype=np.int64)
    position[closure] = np.arange(closure.shape[0])
    counts = sub_reach_starts[closure + 1] - sub_reach_starts[closure]
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    coefficient_index = np.repeat(sub_reach_starts[closure] - starts[:-1], counts) + np.arange(starts[-1])
    next_rows = downstream[closure]
    below = np.where(next_rows >= 0, position[np.maximum(next_rows, 0)], -1)
    order = np.argsort(below, kind='stable')
    has = below[order] >= 0
    network = KernelNetwork(
        starts,
        np.searchsorted(below[order][has], np.arange(closure.shape[0] + 1)).astype(np.int32),
        order[has].astype(np.int32),
        coefficients.c1[coefficient_index],
        coefficients.c2[coefficient_index],
        coefficients.c3[coefficient_index],
        coefficients.c4[coefficient_index],
        np.zeros(closure.shape[0] + 1, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.float32),
    )
    return network, position


def route_losing(kernel: str, network: Network, coefficients: Coefficients, channel: np.ndarray,
                 discharge: np.ndarray, forcing: GridCellRunoff, river_losses: RiverLosses, dates: np.ndarray) -> None:
    """Route the runoff over every river with losing rivers: the rivers in network order in ranges that end at each
    losing river, each losing river giving up its loss from its outflow in every step before the rivers below it are
    routed. discharge is a (rivers, steps + 1) array, as route_region fills."""
    n_steps = discharge.shape[1] - 1
    kernel_network, depth = kernels.kernel_arrays(network, coefficients, forcing, n_steps)
    rows, which = river_losses.rows_in(network)
    share = river_losses.share(dates)[which]
    cap = (river_losses.exponent * river_losses.cap)[which]
    start = 0
    for i, stop in enumerate(np.append(rows + 1, network.size)):
        if stop > start:
            kernels.route(kernel, kernel_network, depth, n_steps, np.array([start], dtype=np.int32),
                          np.array([stop], dtype=np.int32), channel, discharge)
            start = int(stop)
        if i < rows.shape[0]:
            q = discharge[rows[i], 1:]
            q -= np.minimum(share[i] * np.maximum(q, 0), cap[i]).astype(np.float32)

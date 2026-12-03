"""
Routing runoff held in memory, for training the runoff correction: river-route's kernels and coefficients, with the
runoff, the channel state, and the discharge as arrays rather than files.

river-route 4 routes forcing files only, so this module holds what training needs and river-route does not provide:

    RunoffArray    a period's runoff as arrays: the depths of the grid cells the catchments touch, and the volume a
                   meter of depth in each cell gives each river
    RoutingModel   a network routed over a RunoffArray from a channel state; and the impulse responses of gauges to
                   cells, each cell's water routed alone through the rivers below it
    RiverLosses    losing rivers, each giving up a seasonal share of its outflow, up to a cap, at every step. A
                   temporary form for training only; river-route will need its own, configurable, before production
                   routes a correction trained with losses

It is the code of river-route 4's RoutingModel and RunoffArray before they were removed from river-route, unchanged but
for its imports, and calls river-route's kernels (river_route.kernels, river_route.router.static_muskingum) directly.
"""

from collections.abc import Iterable
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
import xarray as xr
from river_route import kernels
from river_route.configs import Configs
from river_route.forcings.bases import BaseGridRunoffForcing, GridCellRunoff
from river_route.kernels import KernelNetwork
from river_route.network import Network
from river_route.router import static_muskingum
from river_route.router.static_muskingum import Coefficients
from river_route.types import DatetimeArray, Float64Array, FloatArray, Int32Array, IntArray, PathInput

__all__ = ['Responses', 'RiverLosses', 'Routed', 'RoutingModel', 'RunoffArray']

@dataclass(eq=False)
class RunoffArray:
    """
    The runoff of a period held in memory: the depths of the grid cells the network's catchments touch, which routing
    reads a span of steps at a time without copying, and the weights that give each river its runoff volume from them.
    """

    depth: FloatArray  # (n_cells, n_steps) C-order runoff depths in meters, each cell's series contiguous, NaN as zero
    dates: DatetimeArray  # (n_steps,) the time of each step
    indptr: IntArray  # (n_rivers + 1,) each river's first weight, then the count of weights
    cell: IntArray  # (n_weights,) the row of depth each weight reads
    weight: FloatArray  # (n_weights,) the runoff volume, in m³, a meter of runoff depth in the cell gives the river
    river_ids: IntArray  # (n_rivers,) riverId of each river the weights describe, in network order

    def __post_init__(self) -> None:
        self.depth = np.ascontiguousarray(self.depth, dtype=np.float32)
        self.dates = np.asarray(self.dates).astype('datetime64[s]')
        self.weight = np.asarray(self.weight, dtype=np.float32)
        if self.depth.ndim != 2 or self.depth.shape[1] != self.dates.shape[0]:
            raise ValueError(f'depth has shape {self.depth.shape}, expected (cells, {self.dates.shape[0]} steps)')
        if self.indptr.shape[0] != self.river_ids.shape[0] + 1 or self.cell.shape != self.weight.shape:
            raise ValueError('indptr, cell, and weight must describe the weights of every river in river_ids')
        if self.cell.size and (self.cell.min() < 0 or self.cell.max() >= self.depth.shape[0]):
            raise ValueError(f'the weights read cells outside the {self.depth.shape[0]} rows of depth')
        return

    @classmethod
    def from_grid(cls, grid: BaseGridRunoffForcing, forcing_files: Iterable[PathInput], start: str, end: str) -> Self:
        """
        Read the steps from start up to end of gridded forcing files, in time order, at the cells of a grid runoff's
        weight table. Files outside the period are skipped. Each file is read whole and then cut to the period.

        Args:
            grid: the grid runoff of the network's weight table, such as a GridRunoff
            forcing_files: the forcing files covering the period, each read as the grid runoff reads them
            start: the first time read, such as '1999-01-01'
            end: the time after the last time read

        Returns:
            RunoffArray: the runoff of every step of the period
        """
        start64, end64 = np.datetime64(pd.Timestamp(start), 's'), np.datetime64(pd.Timestamp(end), 's')
        selected = []
        for forcing_file in forcing_files:
            with xr.open_dataset(forcing_file) as ds:
                times = ds[grid.var_t].to_numpy().astype('datetime64[s]')
            keep = (times >= start64) & (times < end64)
            if keep.any():
                selected.append((forcing_file, keep, times[keep]))
        if not selected:
            raise ValueError(f'no forcing file has a step from {start} up to {end}')
        dates = np.concatenate([times for _, _, times in selected])
        if np.any(np.diff(dates) <= np.timedelta64(0, 's')):
            raise ValueError('the forcing files must be given in time order, and their steps must not overlap')

        n_cells = next(iter(grid.cell_indexes.values())).shape[0]
        depth = np.empty((n_cells, dates.shape[0]), dtype=np.float32)
        column = 0
        for forcing_file, keep, _ in selected:
            runoff, _, conversion_factor = grid.read_runoff(forcing_file)
            n = int(keep.sum())
            # every file is converted to meters, so files in different units can be held together
            depth[:, column : column + n] = grid._by_cell(runoff[keep]) * np.float32(conversion_factor)
            column += n
            del runoff
        return cls(depth, dates, grid.indptr, grid.cell, _volume_of_depth(grid), grid.river_ids)

    @classmethod
    def from_volumes(cls, volumes: FloatArray, dates: DatetimeArray, river_ids: IntArray) -> Self:
        """
        Catchment runoff volumes held as runoff: each river is a cell of its own, read with a weight of one.

        Args:
            volumes: (n_rivers, n_steps) the runoff volume, in m³, of each river's catchment in each step
            dates: (n_steps,) the time of each step
            river_ids: (n_rivers,) riverId of each row, in network order
        """
        n_rivers = int(np.asarray(river_ids).shape[0])
        indptr = np.arange(n_rivers + 1, dtype=np.int64)
        return cls(volumes, dates, indptr, indptr[:-1].copy(), np.ones(n_rivers, np.float32), np.asarray(river_ids))

    @property
    def n_steps(self) -> int:
        return int(self.dates.shape[0])

    @property
    def dt(self) -> int:
        """The runoff step, in seconds, the same between every pair of steps."""
        steps = np.diff(self.dates).astype('timedelta64[s]').astype(np.int64)
        if steps.size == 0 or np.any(steps != steps[0]):
            raise ValueError('runoff must have two or more steps, evenly spaced')
        return int(steps[0])

    def forcing(self, start: int = 0, stop: int | None = None) -> GridCellRunoff:
        """The steps from start up to stop as the runoff routing reads, a view of the held depths."""
        return GridCellRunoff(self.depth[:, start:stop], self.indptr, self.cell, self.weight, self.river_ids)

    def steps(self, start: int, stop: int) -> Self:
        """The steps from start up to stop, the depths a view of these."""
        return replace(self, depth=self.depth[:, start:stop], dates=self.dates[start:stop])

    def with_depth(self, depth: FloatArray) -> Self:
        """The same cells, weights, and dates with other depths, such as corrected ones."""
        depth = np.asarray(depth)
        if depth.shape != self.depth.shape:
            raise ValueError(f'depth must have the shape {self.depth.shape} of the depths it replaces')
        return replace(self, depth=depth)

    def subset(self, river_ids: IntArray) -> Self:
        """
        The runoff of some of the rivers, in the order given, holding only the cells their weights read.

        Raises:
            ValueError: if a river is not one of these
        """
        rows = pd.Index(self.river_ids).get_indexer(np.asarray(river_ids))
        if np.any(rows < 0):
            raise ValueError(f'{np.count_nonzero(rows < 0)} rivers have no runoff here')
        counts = np.diff(self.indptr)[rows]
        indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        take = np.repeat(self.indptr[rows] - indptr[:-1], counts) + np.arange(indptr[-1])
        cells, cell = np.unique(self.cell[take], return_inverse=True)
        depth = self.depth[cells] if cells.shape[0] < self.depth.shape[0] else self.depth
        return replace(
            self,
            depth=depth,
            indptr=indptr,
            cell=cell.astype(np.int64) if cells.shape[0] < self.depth.shape[0] else self.cell[take],
            weight=self.weight[take],
            river_ids=np.asarray(river_ids, dtype=np.int64),
        )


def _volume_of_depth(grid: BaseGridRunoffForcing) -> FloatArray:
    """(n_weights,) the volume, in m³, a meter of depth in each weight's cell gives its river."""
    return (grid._weight(1.0) * np.repeat(grid.catchment_area, np.diff(grid.indptr))).astype(np.float32)


DAY = 86400


@dataclass(frozen=True, eq=False)
class RiverLosses:
    """
    Rivers that lose water: each gives up L = min(s(t) Q, cap) of the outflow Q reaching its outlet in every step,
    where the share s follows the day of the year,

        p(t) = 1 / (1 + exp(-(a + b cos(2π doy / 365.25) + c sin(2π doy / 365.25))))
        s(t) = 1 - (1 - p(t)) ** exponent,   at most exponent * cap

    and exponent is 1 for a river that takes a reach's whole loss, or its share of the reach when the loss is spread
    over several rivers. With s below 1 the flow left is never negative. The day of the year is that of the step's
    date.
    """

    river_ids: IntArray  # (n,) the losing rivers
    coefficients: Float64Array  # (n, 3) a, b, and c of each river's share
    cap: Float64Array  # (n,) the most each river loses, in m³/s
    exponent: Float64Array | None = None  # (n,) each river's share of its losing reach, ones when None

    def __post_init__(self) -> None:
        n = np.asarray(self.river_ids).shape[0]
        object.__setattr__(self, 'river_ids', np.asarray(self.river_ids, dtype=np.int64))
        object.__setattr__(self, 'coefficients', np.asarray(self.coefficients, dtype=np.float64).reshape(n, 3))
        object.__setattr__(self, 'cap', np.asarray(self.cap, dtype=np.float64).reshape(n))
        exponent = np.ones(n) if self.exponent is None else np.asarray(self.exponent, dtype=np.float64).reshape(n)
        object.__setattr__(self, 'exponent', exponent)
        if np.any(self.cap < 0) or np.any(self.exponent <= 0):
            raise ValueError('every cap must be zero or more and every exponent more than zero')
        return

    def share(self, dates: DatetimeArray) -> Float64Array:
        """(n, steps) the share of each losing river's outflow lost in each step."""
        year = 2 * np.pi * pd.DatetimeIndex(np.asarray(dates)).dayofyear.to_numpy() / 365.25
        harmonics = np.stack([np.ones(year.shape[0]), np.cos(year), np.sin(year)])  # (3, steps)
        p = 1 / (1 + np.exp(-(self.coefficients @ harmonics)))
        exponent = self.exponent[:, None]
        return np.where(exponent == 1, p, 1 - (1 - p) ** exponent)

    def rows_in(self, network: Network) -> tuple[IntArray, IntArray]:
        """The network row of each losing river in the network, and its position in these losses."""
        rows = pd.Index(network.river_ids).get_indexer(self.river_ids)
        inside = np.flatnonzero(rows >= 0)
        order = np.argsort(rows[inside], kind='stable')
        return rows[inside][order], inside[order]


class Routed(NamedTuple):
    """Discharge routed from runoff in memory, and the channel state at the end."""

    dates: DatetimeArray  # (times,) the end of each runoff step routed, or each day with daily
    discharge: FloatArray  # (rivers, times) m³/s of the rivers asked for, in their order
    river_ids: IntArray  # (rivers,) the river of each row of discharge
    state: FloatArray  # the channel state at the end, one value per sub-reach, to route on from


class Responses(NamedTuple):
    """
    The impulse responses of gauges to grid cells: for each gauge, the cells upstream of it and the daily mean
    discharge, in m³/s, that a meter of runoff depth over one day in the cell gives the gauge on each of n_lags days.
    With linear routing a gauge's discharge is the sum over its cells of their depths convolved with these.
    """

    cells: list[IntArray]  # for each gauge, the cells (rows of the runoff's depth) it receives water from
    responses: list[FloatArray]  # for each gauge, (cells, n_lags) its daily mean response to each cell
    captured: Float64Array  # (gauges,) the share of its cells' water that reaches each gauge within n_lags days


class RoutingModel:
    """
    A network and its routing options, routed over runoff held in memory.

    The coefficients of each runoff step are prepared once and kept. The channel state is one value per sub-reach of
    the network at the runoff step routed, so a state is routed on only by a model of the same network, k, x, and step.
    """

    def __init__(
        self,
        network: Network,
        configs: Configs | None = None,
        *,
        river_losses: RiverLosses | None = None,
        kernel: str = 'auto',
        threads: int = 1,
    ) -> None:
        """
        Args:
            network: the rivers routed
            configs: the dt_routing, use_subreaches, use_subcycles, and invalid_coefficients of a Configs, by default
                dt_routing auto with sub-reaches and subcycles, which make every river valid
            river_losses: rivers that lose water, routed so that each loss is taken before any river below reads it
            kernel: the routing kernel, as Router.route takes it
            threads: the threads routing is split over, when route is given a thread pool
        """
        if threads < 1:
            raise ValueError('threads must be at least 1')
        self.network = network
        self.configs = configs or Configs(
            dt_routing='auto', use_subreaches=True, use_subcycles=True, invalid_coefficients='raise'
        )
        self.dt_routing = None if self.configs.dt_routing == 'auto' else int(self.configs.dt_routing)
        self.river_losses = river_losses
        self.kernel = kernels.choose_kernel(kernel)
        self.threads = threads
        self._coefficients: dict[int, Coefficients] = {}
        return

    @classmethod
    def from_configs(cls, configs: Configs, **kwargs) -> Self:
        """A model of the network_file of a Configs, routed with its options."""
        return cls(Network.from_configs(configs), configs, **kwargs)

    def __repr__(self) -> str:
        losses = 0 if self.river_losses is None else self.river_losses.river_ids.shape[0]
        return f'{type(self).__name__}(n_rivers={self.network.size:,}, losing_rivers={losses}, kernel={self.kernel!r})'

    def _copy(self, network: Network) -> Self:
        model = type(self).__new__(type(self))
        model.__dict__.update(self.__dict__)
        model.network = network
        model._coefficients = {}
        return model

    def with_parameters(self, k: Float64Array, x: Float64Array) -> Self:
        """The same model with every river's k and x replaced, sharing the network's topology and routing blocks."""
        return self._copy(self.network.with_parameters(k, x))

    def with_river_losses(self, river_losses: RiverLosses | None) -> Self:
        """The same model with other river losses, or none."""
        model = self._copy(self.network)
        model._coefficients = self._coefficients
        model.river_losses = river_losses
        return model

    def subset(self, outlets: IntArray) -> Self:
        """
        The model of the rivers upstream of any of the outlets, the outlets included, in network order. A river whose
        downstream river is not kept becomes an outlet.

        Raises:
            ValueError: if an outlet is not in the network
        """
        table = self.network._df
        targets = pd.Index(self.network.river_ids).get_indexer(np.unique(np.asarray(outlets)))
        if np.any(targets < 0):
            raise ValueError(f'{np.count_nonzero(targets < 0)} outlets are not in the network')
        counts = self.network.upstream_counts
        edges = np.zeros(table.shape[0] + 1, dtype=np.int64)
        np.add.at(edges, targets - counts[targets], 1)
        np.add.at(edges, targets + 1, -1)
        subset = table[np.cumsum(edges[:-1]) > 0].copy()
        subset.loc[~subset['nextRiverId'].isin(subset['riverId']), 'nextRiverId'] = -1
        return self._copy(Network(subset.reset_index(drop=True)))

    def coefficients(self, dt_runoff: int) -> Coefficients:
        """Each river's sub-reaches and their coefficients at a runoff step, in seconds, prepared once."""
        if dt_runoff not in self._coefficients:
            if self.dt_routing is not None and (self.dt_routing > dt_runoff or dt_runoff % self.dt_routing):
                raise ValueError(f'dt_routing {self.dt_routing} must divide the runoff step of {dt_runoff} s')
            self._coefficients[dt_runoff] = static_muskingum.prepare_routing(
                self.network, self.configs, dt_runoff, self.dt_routing
            )
        return self._coefficients[dt_runoff]

    def initial_state(self, dt_runoff: int) -> FloatArray:
        """An empty channel: zero discharge in every sub-reach."""
        return np.zeros(int(self.coefficients(dt_runoff).sub_reach_starts[-1]), dtype=np.float32)

    def route(
        self,
        runoff: RunoffArray,
        state: FloatArray | None = None,
        *,
        rivers: IntArray | None = None,
        daily: bool = False,
        span_steps: int | None = None,
        thread_pool: Executor | None = None,
    ) -> Routed:
        """
        Route runoff in memory from a channel state.

        Args:
            runoff: the runoff, whose weights describe the rivers of the network in network order
            state: the channel state to start from, as a Routed of this model left it; an empty channel when None. It
                is not changed
            rivers: the rivers whose discharge is returned, every river when None
            daily: return each day's mean discharge rather than the discharge of each step; spans then hold whole days
            span_steps: route this many steps at a time, so only that much discharge of every river is held at once;
                the whole runoff at once when None. With daily it is rounded down to whole days
            thread_pool: threads to route the sub-watersheds of each span on, self.threads of them; not with losses

        Returns:
            Routed: the dates, the discharge of the rivers asked for, and the channel state at the end
        """
        if not np.array_equal(runoff.river_ids, self.network.river_ids):
            raise ValueError('the runoff weights must describe the rivers of the network, in network order')
        dt = runoff.dt
        coefficients = self.coefficients(dt)
        channel_state = (
            self.initial_state(dt) if state is None else np.array(state, dtype=np.float32, copy=True)
        )
        if channel_state.shape[0] != coefficients.sub_reach_starts[-1]:
            raise ValueError('the state is not one of this model: its sub-reaches differ')
        rows = (
            np.arange(self.network.size)
            if rivers is None
            else pd.Index(self.network.river_ids).get_indexer(np.asarray(rivers))
        )
        if np.any(rows < 0):
            raise ValueError(f'{np.count_nonzero(rows < 0)} rivers asked for are not in the network')
        n_steps = runoff.n_steps
        step_day = runoff.dates.astype('datetime64[D]')
        days, day_of_step = np.unique(step_day, return_inverse=True)
        spans = self._spans(n_steps, day_of_step if daily else None, span_steps)
        out = np.zeros((rows.shape[0], days.shape[0] if daily else n_steps), dtype=np.float32)
        longest = max(stop - start for start, stop in spans)
        memory = np.empty(self.network.size * (longest + 1), dtype=np.float32)
        for start, stop in spans:
            discharge = memory[: self.network.size * (stop - start + 1)].reshape(self.network.size, -1)
            self._route_span(runoff, start, stop, coefficients, channel_state, discharge, thread_pool)
            if daily:
                day = day_of_step[start:stop]
                day_starts = np.flatnonzero(np.concatenate(([True], np.diff(day) > 0)))
                totals = np.add.reduceat(discharge[rows, 1:], day_starts, axis=1, dtype=np.float64)
                out[:, day[day_starts]] += (totals / np.bincount(day_of_step)[day[day_starts]]).astype(np.float32)
            else:
                out[:, start:stop] = discharge[rows, 1:]
        dates = days.astype('datetime64[s]') if daily else runoff.dates
        return Routed(dates, out, self.network.river_ids[rows], channel_state)

    @staticmethod
    def _spans(n_steps: int, day_of_step: IntArray | None, span_steps: int | None) -> list[tuple[int, int]]:
        if span_steps is None or span_steps >= n_steps:
            return [(0, n_steps)]
        if span_steps < 1:
            raise ValueError('span_steps must be at least 1')
        if day_of_step is None:
            return [(start, min(start + span_steps, n_steps)) for start in range(0, n_steps, span_steps)]
        day_starts = np.flatnonzero(np.concatenate(([True], np.diff(day_of_step) > 0)))
        spans, start = [], 0
        while start < n_steps:
            # the last day start within span_steps of the start, or the next day start when a day is longer
            limit = start + span_steps
            later = day_starts[(day_starts > start) & (day_starts <= limit)]
            stop = int(later[-1]) if later.size else int(day_starts[day_starts > start][0]) if (day_starts > start).any() else n_steps
            if limit >= n_steps:
                stop = n_steps
            spans.append((start, stop))
            start = stop
        return spans

    def _route_span(
        self,
        runoff: RunoffArray,
        start: int,
        stop: int,
        coefficients: Coefficients,
        channel_state: FloatArray,
        discharge: FloatArray,
        thread_pool: Executor | None,
    ) -> None:
        forcing = runoff.forcing(start, stop)
        if self.river_losses is None:
            kernels.route_region(
                self.kernel, self.network, coefficients, channel_state, discharge, forcing, thread_pool, self.threads
            )
            return
        route_losing(
            self.kernel,
            self.network,
            coefficients,
            channel_state,
            discharge,
            forcing,
            self.river_losses,
            runoff.dates[start:stop],
        )
        return

    def responses(
        self, runoff: RunoffArray, gauges: IntArray, n_lags: int, *, dt: int = 3600, pulse_days: int = 1
    ) -> Responses:
        """
        The daily impulse responses of gauges to the grid cells of a runoff's weights: each cell's water is routed
        through the rivers downstream of the rivers it touches, one routing per cell, as a meter of depth spread evenly
        over pulse_days days of steps of dt seconds.

        Args:
            runoff: whose weights (indptr, cell, weight) give each river its volume from each cell; its depths are not read
            gauges: the riverId of each gauge
            n_lags: the days of response kept
            dt: the routing's runoff step, in seconds, a divisor of a day
            pulse_days: the days the meter of depth is spread over

        Returns:
            Responses: each gauge's cells, their responses, and the share of their water each gauge captures
        """
        if DAY % dt:
            raise ValueError('dt must divide a day')
        if not np.array_equal(runoff.river_ids, self.network.river_ids):
            raise ValueError('the runoff weights must describe the rivers of the network, in network order')
        network, coefficients = self.network, self.coefficients(dt)
        steps_per_day = DAY // dt
        n_rivers, n_cells = network.size, runoff.depth.shape[0]
        downstream = network.downstream_indices.astype(np.int64)
        upstream = network.upstream_counts.astype(np.int64)
        sub_reach_starts = coefficients.sub_reach_starts.astype(np.int64)
        gauge_rows = pd.Index(network.river_ids).get_indexer(np.asarray(gauges))
        if np.any(gauge_rows < 0):
            raise ValueError(f'{np.count_nonzero(gauge_rows < 0)} gauges are on rivers not in the network')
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
        pulse[0, : pulse_days * steps_per_day] = 1 / (pulse_days * steps_per_day)
        for c in range(n_cells):
            entries = order[cell_starts[c] : cell_starts[c + 1]]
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
            channel_state = np.zeros(int(kernel_network.sub_reach_starts[-1]), dtype=np.float32)
            discharge = np.zeros((closure.shape[0], n_steps + 1), dtype=np.float32)
            blocks = np.array([0], dtype=np.int32), np.array([closure.shape[0]], dtype=np.int32)
            kernels.route(self.kernel, kernel_network, pulse, n_steps, *blocks, channel_state, discharge)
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
        return Responses(
            [np.array(c, dtype=np.int64) for c in cells_of],
            [np.array(h, dtype=np.float32).reshape(len(h), n_lags) for h in responses_of],
            captured,
        )


def _closure_network(
    closure: IntArray, downstream: IntArray, sub_reach_starts: IntArray, coefficients: Coefficients, n_rivers: int
) -> tuple[KernelNetwork, IntArray]:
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
    inflow_rivers = order[has].astype(np.int32)
    inflow_starts = np.searchsorted(below[order][has], np.arange(closure.shape[0] + 1)).astype(np.int32)
    network = KernelNetwork(
        starts,
        inflow_starts,
        inflow_rivers,
        coefficients.c1[coefficient_index],
        coefficients.c2[coefficient_index],
        coefficients.c3[coefficient_index],
        coefficients.c4[coefficient_index],
        np.zeros(closure.shape[0] + 1, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.float32),
    )
    return network, position


def route_losing(
    kernel: str,
    network: Network,
    coefficients: Coefficients,
    channel_state: FloatArray,
    discharge: FloatArray,
    forcing,
    river_losses: RiverLosses,
    dates: DatetimeArray,
) -> None:
    """
    Route one span of runoff over every river of the network with losing rivers: the rivers are routed in network order
    in ranges that end at each losing river, and each losing river gives up its loss from its outflow in every step
    before the rivers below it are routed. discharge is a (river, steps + 1) array as route_region fills.
    """
    n_steps = discharge.shape[1] - 1
    kernel_network, depth = kernels.kernel_arrays(network, coefficients, forcing, n_steps)
    rows, which = river_losses.rows_in(network)
    share = river_losses.share(dates)[which]
    cap = (river_losses.exponent * river_losses.cap)[which]
    stops = np.append(rows + 1, network.size)
    start = 0
    for i, stop in enumerate(stops):
        if stop > start:
            kernels.route(
                kernel,
                kernel_network,
                depth,
                n_steps,
                np.array([start], dtype=np.int32),
                np.array([stop], dtype=np.int32),
                channel_state,
                discharge,
            )
            start = int(stop)
        if i < rows.shape[0]:
            q = discharge[rows[i], 1:]
            q -= np.minimum(share[i] * np.maximum(q, 0), cap[i]).astype(np.float32)
    return


def _as_int32(values: IntArray) -> Int32Array:
    return np.asarray(values, dtype=np.int32)

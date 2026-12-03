"""
The settings of a run: where its files are (Paths), how the correction is trained (Options), and how many processes
train it (Compute), and the period every step shares.

A work folder holds everything a run writes:

    inputs/                     cells, gauges, observed discharge, daily runoff, river weights, basins (inputs.py)
    losses/                     the reaches between nested gauges and the gauges that may lose water (river_losses.py)
    responses/<routing>/        each basin's impulse responses, cached: they depend on the routing only (responses.py)
    trials/<trial>/             a trained correction: each basin's outputs, the scores, and the exported model
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# 1950 spins the channels and the lagged features up; every later year is either trained on or held out
DAYS = pd.date_range('1950-01-01', '2024-12-31', freq='D')
HELD_OUT_BLOCKS = [(1956, 1960), (1971, 1975), (1986, 1990), (2001, 2005), (2016, 2020)]
GRID_STEPS = {'ERA5': 0.25, 'ERA5Land': 0.1}  # degrees; x_index from 0 east, y_index from 90 north


def period_masks() -> dict[str, np.ndarray]:
    """(days,) masks of the scored periods: train is every year from 1951 outside the held-out 5-year blocks, test is
    the blocks."""
    years = DAYS.year.to_numpy()
    held = np.zeros(len(DAYS), dtype=bool)
    for first, last in HELD_OUT_BLOCKS:
        held |= (years >= first) & (years <= last)
    return {'train': (years >= 1951) & ~held, 'test': held}


def training_days(train_all: bool) -> np.ndarray:
    """(days,) the days trained on: every year from 1951 for a production model, else the train period."""
    return (DAYS.year.to_numpy() >= 1951) if train_all else period_masks()['train']


@dataclass(frozen=True)
class Paths:
    work: Path  # the run's folder
    network: Path  # the routing network trained against: riverId, nextRiverId, upstreamCount, muskingumK, muskingumX
    weights: Path  # the grid weights of the forcing: river_id, x_index, y_index, area_sqm
    forcings: Path  # the hourly runoff, <year>.zarr, variable ro
    gauge_db: Path  # the gauge database (river-gauge-data)
    grid: str = 'ERA5'  # ERA5 or ERA5Land, for the cell positions

    @property
    def inputs(self) -> Path:
        return self.work / 'inputs'

    @property
    def losses(self) -> Path:
        return self.work / 'losses'

    def responses(self, split_cells: bool) -> Path:
        return self.work / 'responses' / ('calibrated-splitstem' if split_cells else 'calibrated')

    def trial(self, name: str) -> Path:
        return self.work / 'trials' / name


@dataclass(frozen=True)
class Options:
    """How the correction is trained. The defaults are both production runs'; they differ in the first three."""

    split_cells: bool = False  # cut each grid cell into one piece per gauged area its rivers drain to
    blend: float = 0.0  # S > 0: mix the models of the areas holding at least S of a cell (areas.plan_areas)
    base_cap: float = 1.0  # the baseflow term at most this many times the cell's mean depth
    bound: float = 3.0  # the daily multiplier at most this
    floor: float = 20.0  # and at least 1 / floor
    hidden: int = 16  # hidden units of each area's MLP
    event_weight: float = 2.0  # weight of 1 - soft F1 of the days above each gauge's event_quantile
    event_quantile: float = 0.95
    out_penalty: float = 0.1  # weight of the corrected depths' squared log ratio to the raw depths
    penalty: float = 1e-3  # weight of the parameters' squares
    lr: float = 0.01
    steps: int = 200  # at most this many Adam steps per area
    patience: int = 20  # steps without improvement before an area stops
    train_all: bool = True  # train on every year (production); False holds the test blocks out, to score them

    def __post_init__(self) -> None:
        if self.split_cells and self.blend:
            raise ValueError('a split cell belongs to one area: blend needs whole cells')


@dataclass(frozen=True)
class Compute:
    """How the basins are spread over processes and the GPU; none of it changes the result."""

    jobs: int = 28  # basins trained at once
    giants: int = 40  # the heaviest basins (cells x gauges), trained in a pool of their own, every level on the GPU
    giant_jobs: int = 6  # giant basins trained at once, set by memory
    mps_limit: float = 0.3  # each process's cap on GPU memory, a share of Metal's recommended working set
    max_pairs: int = 20_000  # (gauge, cell) pairs routed at once in a group of areas
    max_cells: int = 1_500  # cells whose model inputs a group holds at once
    max_gauges: int = 2_000  # gauges a group routes at once

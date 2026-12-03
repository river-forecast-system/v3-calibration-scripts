"""
The production ERA5-Land runoff correction: prepared inputs, losing rivers, training on every year 1951-2024 against the
ERA5 pass 1 routing, export, and ERA5-Land 1950-2025 corrected, and the videos of the change. Whole grid cells, each
corrected by the model of the gauged area holding the most of it; where a gauged area holds the most of no cell, each
cell of which it holds at least 5% mixes the models of every area holding at least 5% of it (blend 0.05). The baseflow
term reaches up to twice the cell's mean depth. Every step skips what it has written, so running it again continues
where it stopped.

    DATA_ROOT=~/data/rfsv3 python scripts/era5land.py
"""

import logging
import os
from pathlib import Path

from rfs_runoff import inputs, production, river_losses, trial, video
from rfs_runoff.config import Compute, Options, Paths

DATA = Path(os.environ.get('DATA_ROOT', '~/data/rfsv3')).expanduser()
TRIAL = 'production_blend0.05_base-cap2_river-losses_all-years'
paths = Paths(
    work=DATA / 'calibration' / 'runoff_era5land',
    network=DATA / 'routing' / 'global' / 'network_pass1.parquet',
    weights=DATA / 'routing' / 'global' / 'gridweights_ERA5Land_global.parquet',
    forcings=DATA / 'forcings' / 'era5land',
    gauge_db=Path(os.environ.get('GAUGE_DB', '~/data/river-gauge-data/data/river-gauges-20261025.duckdb')).expanduser(),
    grid='ERA5Land',
)
options = Options(blend=0.05, base_cap=2.0)
compute = Compute(jobs=28, giants=40, giant_jobs=6, mps_limit=0.4)  # basin 340084918 needs 128 GB of GPU memory

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    inputs.prepare(paths, jobs=compute.jobs)
    river_losses.find_losing_gauges(paths)
    trial.train(paths, TRIAL, options, compute)
    production.export(paths, TRIAL)
    model = paths.trial(TRIAL) / 'runoff_correction.pt'
    corrected = DATA / 'calibration' / 'forcings' / f'era5land_corrected_{TRIAL}'
    production.correct_forcings(model, paths.forcings, corrected, 1950, 2025, jobs=4)
    video.difference_videos(paths.forcings, 'ERA5-Land', corrected, model, 1950, 2025, jobs=16)

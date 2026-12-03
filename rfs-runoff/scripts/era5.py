"""
The production ERA5 runoff correction: prepared inputs, losing rivers, training on every year 1951-2024 against the pass
1 routing, export, and ERA5 1940-2024 corrected, and the videos of the change. Each grid cell is cut into one piece per
gauged area its rivers drain to (split cells). Every step skips what it has written, so running it again continues where
it stopped.

The ERA5 production model in use, trials/production_T61-event-loss_river-losses_all-years, was trained by the
calibration repository's earlier code with these settings; this script trains the same weights (checked bit for bit on
sample basins, scratch/runoff_package/check_era5.py) in a trial of its own.

    DATA_ROOT=~/data/rfsv3 python scripts/era5.py
"""

import logging
import os
from pathlib import Path

from rfs_runoff import inputs, production, river_losses, trial, video
from rfs_runoff.config import Compute, Options, Paths

DATA = Path(os.environ.get('DATA_ROOT', '~/data/rfsv3')).expanduser()
TRIAL = 'production_split-cells_base-cap1_river-losses_all-years'
paths = Paths(
    work=DATA / 'calibration' / 'runoff',
    network=DATA / 'routing' / 'global' / 'network_pass1.parquet',
    weights=DATA / 'routing' / 'global' / 'gridweights_ERA5_global.parquet',
    forcings=Path(os.environ.get('ERA5', '~/river-forecast-system-v3/forcings/era5')).expanduser(),
    gauge_db=Path(os.environ.get('GAUGE_DB', '~/data/river-gauge-data/data/river-gauges-20261025.duckdb')).expanduser(),
    grid='ERA5',
)
options = Options(split_cells=True, base_cap=1.0)
compute = Compute(jobs=28, giants=40, giant_jobs=6)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    inputs.prepare(paths, jobs=compute.jobs)
    river_losses.find_losing_gauges(paths)
    trial.train(paths, TRIAL, options, compute)
    production.export(paths, TRIAL)
    model = paths.trial(TRIAL) / 'runoff_correction.pt'
    corrected = DATA / 'calibration' / 'forcings' / f'era5_corrected_{TRIAL}'
    production.correct_forcings(model, paths.forcings, corrected, 1940, 2024, jobs=4)
    video.difference_videos(paths.forcings, 'ERA5', corrected, model, 1940, 2024, jobs=4)

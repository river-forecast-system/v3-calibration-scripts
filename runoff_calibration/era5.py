"""
The production ERA5 runoff correction: prepared inputs, losing rivers, training on every year 1951-2024 against the pass
1 routing, export, and ERA5 1940-2024 corrected, and the videos of the change. Each grid cell is cut into one piece per
gauged area its rivers drain to (split cells). Every step skips what it has written, so running it again continues where
it stopped.

The trial is the ERA5 production model in use, which the calibration repository's earlier code trained with these
settings; this code trains the same weights (checked bit for bit on sample basins), so its finished trial is kept and
every step after it skips what that run wrote. Delete the trial to train it again with this code.

    source config.sh && $PYTHON runoff_calibration/era5.py

The paths come from config.sh, which pipeline.sh sources; pipeline.sh runs this script as one of its steps.
"""

import logging
import os
from pathlib import Path

from rfs_calibration.runoff import inputs, production, river_losses, trial, video
from rfs_calibration.runoff.config import Compute, Options, Paths

ROUTING, CALIBRATION = Path(os.environ['ROUTING']), Path(os.environ['CALIBRATION'])
TRIAL = 'production_T61-event-loss_river-losses_all-years'
paths = Paths(
    work=CALIBRATION / 'runoff',
    network=ROUTING / 'global' / 'network_pass1.parquet',
    weights=ROUTING / 'global' / 'gridweights_ERA5_global.parquet',
    forcings=Path(os.environ['ERA5']),
    gauge_db=Path(os.environ['GAUGE_DB']),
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
    corrected = CALIBRATION / 'forcings' / f'era5_corrected_{TRIAL}'
    production.correct_forcings(model, paths.forcings, corrected, 1940, 2024, jobs=4)
    video.difference_videos(paths.forcings, 'ERA5', corrected, model, 1940, 2024, jobs=4)

"""
Paths, periods, and shared readers of the runoff correction.

Every path is set by an environment variable, which config.sh exports:

    RUNOFF_WORK     the folder the runoff calibration writes: inputs, losses, trials, responses (default
                    $CALIBRATION/runoff)
    RUNOFF_INPUTS   the prepared inputs: cells, gauges, ERA5 daily, river weights (default $RUNOFF_WORK/inputs)
    ROUTING         the routing folder: the calibrated network.parquet the correction is trained against, and the ERA5
                    grid weights, of 1_inputs/ and 2_routing_calibration/
    RUNOFF_GRID     the forcing's grid, ERA5 (0.25 degree, the default) or ERA5Land (0.1 degree): its grid weights
                    gridweights_<grid>_global.parquet and its cell size
    RUNOFF_FORCINGS the hourly runoff stores the correction trains on and corrects, <year>.zarr (default $ERA5)
    ERA5            the hourly ERA5 runoff stores, <year>.zarr
    GAUGE_DB        the gauge database
    RUNOFF_NETWORK  the network trained against, its k, x and order (default $ROUTING/global/network.parquet)
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


CALIBRATION = _path('CALIBRATION', Path('~/data/rfsv3/calibration'))
WORK = _path('RUNOFF_WORK', CALIBRATION / 'runoff')
GLOBAL = _path('RUNOFF_INPUTS', WORK / 'inputs')
TRIALS = WORK / 'trials'
ROUTING = _path('ROUTING', Path('~/data/rfsv3/routing'))
# the calibrated routing the correction trains against, 2_routing_calibration/5_routing_parameters.py; pipeline.sh
# points it at the first pass, network_pass1.parquet
NETWORK = _path('RUNOFF_NETWORK', ROUTING / 'global' / 'network.parquet')
GRID = os.environ.get('RUNOFF_GRID', 'ERA5')
GRID_STEP = {'ERA5': 0.25, 'ERA5Land': 0.1}[GRID]  # degrees; x_index from 0 east, y_index from 90 north
WEIGHTS = ROUTING / 'global' / f'gridweights_{GRID}_global.parquet'  # its columns: river_id, x_index, y_index, area_sqm
# the forcings trained on and corrected; named ERA5 where the code was written for it, whichever grid it is
ERA5 = _path('RUNOFF_FORCINGS', _path('ERA5', Path('~/data/rfsv3/forcings/era5')))
GAUGE_DB = _path('GAUGE_DB', Path('~/data/river-gauge-data/data/river-gauges-20261025.duckdb'))

# 1950 spins the channels and the lagged features up; every later year is either trained on or held out
DAYS = pd.date_range('1950-01-01', '2024-12-31', freq='D')
HELD_OUT_BLOCKS = [(1956, 1960), (1971, 1975), (1986, 1990), (2001, 2005), (2016, 2020)]
# training years set aside to choose a design per basin: 7 of the 49 training years, 14.7% of their observations
VALIDATION_YEARS = [1965, 1966, 1981, 1982, 1996, 1997, 2011]


def period_masks(validation: bool = False) -> dict[str, np.ndarray]:
    """(days,) masks of each scored period: train is every year from 1951 outside the held-out 5-year blocks, test is
    the blocks, and test_early and test_late the blocks before and after 1980. validation is VALIDATION_YEARS, which
    train leaves out when validation is True and includes otherwise."""
    years = DAYS.year.to_numpy()
    held = np.zeros(len(DAYS), dtype=bool)
    for first, last in HELD_OUT_BLOCKS:
        held |= (years >= first) & (years <= last)
    chosen = np.isin(years, VALIDATION_YEARS)
    return {
        'train': (years >= 1951) & ~held & ~(chosen & validation),
        'validation': chosen,
        'test': held,
        'test_early': held & (years < 1980),
        'test_late': held & (years >= 1980),
    }


def read_network(path: Path = NETWORK) -> pd.DataFrame:
    return pd.read_parquet(path)

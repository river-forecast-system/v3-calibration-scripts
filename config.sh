# Settings of every calibration step, sourced by pipeline.sh and the scripts it runs. Each is exported, and each keeps a
# value already set in the environment, so a run is configured without editing this file:
#
#   REFIT_ROUTING=1 ./pipeline.sh
#
# Paths are absolute or relative to the repository root, where the scripts run.

# ----------------------------------------------------------------------------------------------------------------------
# Inputs, only read
# ----------------------------------------------------------------------------------------------------------------------
export DATA_ROOT=${DATA_ROOT:-$HOME/data/rfsv3}
export HYDROGRAPHY=${HYDROGRAPHY:-$DATA_ROOT/hydrography}  # the published v3 hydrography
export ERA5=${ERA5:-$HOME/river-forecast-system-v3/forcings/era5}  # hourly ERA5 runoff, <year>.zarr, 1940-2024
export ERA5LAND=${ERA5LAND:-$DATA_ROOT/forcings/era5land}  # hourly ERA5-Land runoff, <year>.zarr, inputs/era5land_zarr.py
export GAUGE_DB=${GAUGE_DB:-$HOME/data/river-gauge-data/data/river-gauges-20261025.duckdb}  # river-gauge-data
export PYTHON=${PYTHON:-.venv/bin/python}
# a sample file of each forcing grid the weights are made on. ERA5's ships in sample_grids/; ERA5-Land and IFS do not
export ERA5_GRID=${ERA5_GRID:-sample_grids/era5_721x1440.nc}
export ERA5LAND_GRID=${ERA5LAND_GRID:-$ERA5LAND/2000.zarr}  # any ERA5-Land file
export IFS_GRIB=${IFS_GRIB:-$DATA_ROOT/forcings/samples/ifs_o1280.grib}  # any IFS ENFO/ENFH GRIB file, O1280

# ----------------------------------------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------------------------------------
# the routing folder, published beside the hydrography as routing/: the reference, baseline and calibrated
# network.parquet, and the grid weights of every forcing
export ROUTING=${ROUTING:-$DATA_ROOT/routing}
# the calibration runs: the prepared inputs, the fits, the trials, the corrected forcings. Kept, not published
export CALIBRATION=${CALIBRATION:-$DATA_ROOT/calibration}

# ----------------------------------------------------------------------------------------------------------------------
# Routing calibration
# ----------------------------------------------------------------------------------------------------------------------
# The regional equations every calibration starts from: the baseline routing of every river, and the celerity the
# stretches multiply. A refit (REFIT_ROUTING=1) starts from them and writes its own run; copying that run's best.json
# here makes it the new baseline.
export ROUTING_EQUATIONS=${ROUTING_EQUATIONS:-config/routing_equations.json}
# 1 refits the regional equations and the pass 1 stretches; 0 keeps the routing already fitted (network_pass1.parquet
# and the stretch runs it was written from). Repeating the fits changes the routing little if at all
export REFIT_ROUTING=${REFIT_ROUTING:-0}
# the refit of the regional equations: the gauge and period inputs (also read by plan_basins.py) and the run
export EQUATIONS_INPUTS=${EQUATIONS_INPUTS:-$CALIBRATION/routing/equations-inputs_10yr-periods_no-caravan}
export EQUATIONS_RUN=${EQUATIONS_RUN:-$CALIBRATION/routing/equations_refit}
# each gauged basin's period and inputs (plan_basins.py), and basins.json in it
export BASINS_ROOT=${BASINS_ROOT:-$CALIBRATION/routing/basins-inputs_20yr}
export BASINS=${BASINS:-$BASINS_ROOT/basins.json}
# the stretch runs, a run folder per basin: pass 1 on ERA5; pass 2 on the corrected ERA5, from pass 1's fit
export STRETCHES_PASS1=${STRETCHES_PASS1:-$CALIBRATION/routing/stretches_0.2-2.0_pass1}
export STRETCHES_PASS2=${STRETCHES_PASS2:-$CALIBRATION/routing/stretches_0.2-2.0_pass2}
export STRETCHES=${STRETCHES:-$STRETCHES_PASS1}  # what run_stretches.sh fits, from START_FROM_STRETCHES if set
export START_FROM_STRETCHES=${START_FROM_STRETCHES:-}
export FORCINGS=${FORCINGS:-$ERA5}  # the runoff the stretches are fitted on
# 1 runs pass 2, which writes the published network.parquet. The calibration phases found alternating routing and
# runoff calibration added nothing; compare its stretch scores with pass 1's before relying on it
export ROUTING_PASS2=${ROUTING_PASS2:-0}
# basins fitted at once x sets each routes at once x threads each set routes on may not exceed the cores; every set
# holds its basin's 20 years of runoff in memory, about 2.8 GB a year for 80,000 ERA5 cells
export STRETCH_BASINS=${STRETCH_BASINS:-4}
export STRETCH_CONCURRENT=${STRETCH_CONCURRENT:-4}
export STRETCH_THREADS=${STRETCH_THREADS:-2}

# ----------------------------------------------------------------------------------------------------------------------
# Lake calibration. No script exists yet; pipeline.sh stops at it unless SKIP_LAKES=1. Its expected output, one table per
# pass of riverId, muskingumK, muskingumX for the lake reaches, overrides the stretches in routing_parameters.py
# ----------------------------------------------------------------------------------------------------------------------
export LAKES_PASS1=${LAKES_PASS1:-$CALIBRATION/routing/lakes_pass1}
export LAKES_PASS2=${LAKES_PASS2:-$CALIBRATION/routing/lakes_pass2}
export SKIP_LAKES=${SKIP_LAKES:-0}

# ----------------------------------------------------------------------------------------------------------------------
# Runoff calibration: runoff_calibration/era5.py and era5land.py hold their own settings; these are where they write
# ----------------------------------------------------------------------------------------------------------------------
# the ERA5 corrected by the ERA5 model, which pass 2 of the stretches is fitted on (runoff_calibration/era5.py)
export CORRECTED_ERA5=${CORRECTED_ERA5:-$CALIBRATION/forcings/era5_corrected_production_T61-event-loss_river-losses_all-years}

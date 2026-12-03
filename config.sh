# Settings of every calibration step, sourced by the run_*.sh scripts. Each is exported, and each keeps a value already
# set in the environment, so a run is configured without editing this file:
#
#   RUNOFF_JOBS=16 3_runoff_calibration/run_production.sh
#
# Paths are absolute or relative to the repository root, where the scripts run. rfs_calibration.runoff.config reads
# the same variables.

# ----------------------------------------------------------------------------------------------------------------------
# Inputs, only read
# ----------------------------------------------------------------------------------------------------------------------
export DATA_ROOT=${DATA_ROOT:-$HOME/data/rfsv3}
export HYDROGRAPHY=${HYDROGRAPHY:-$DATA_ROOT/hydrography}  # the published v3 hydrography
export ERA5=${ERA5:-$HOME/river-forecast-system-v3/forcings/era5}  # hourly ERA5 runoff, <year>.zarr, 1940-2024
export GAUGE_DB=${GAUGE_DB:-$HOME/data/river-gauge-data/data/river-gauges-20261025.duckdb}  # river-gauge-data
export PYTHON=${PYTHON:-.venv/bin/python}
# a sample file of each forcing grid the weights are made on. ERA5's ships in sample_grids/; ERA5-Land and IFS do not
export ERA5_GRID=${ERA5_GRID:-sample_grids/era5_721x1440.nc}
export ERA5LAND=${ERA5LAND:-$DATA_ROOT/forcings/era5land}  # hourly ERA5-Land runoff, <year>.zarr, 1_inputs/5_era5land_zarr.py
export ERA5LAND_GRID=${ERA5LAND_GRID:-$ERA5LAND/2000.zarr}  # any ERA5-Land file
export IFS_GRIB=${IFS_GRIB:-$DATA_ROOT/forcings/samples/ifs_o1280.grib}  # any IFS ENFO/ENFH GRIB file, O1280

# ----------------------------------------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------------------------------------
# the routing folder, published beside the hydrography as routing/: the reference, baseline and calibrated
# network.parquet, and the grid weights of every forcing
export ROUTING=${ROUTING:-$DATA_ROOT/routing}
# the calibration runs: the prepared inputs, the fits, the trials. Kept, not published
export CALIBRATION=${CALIBRATION:-$DATA_ROOT/calibration}

# ----------------------------------------------------------------------------------------------------------------------
# Routing calibration, 2_routing_calibration/run_stretches.sh
# ----------------------------------------------------------------------------------------------------------------------
# the regional equations (1_regional_equations.py): its inputs, its run (best.json), and an optional earlier fit to
# start from, such as phase 1's P13, which is not in this repository
export EQUATIONS_INPUTS=${EQUATIONS_INPUTS:-$CALIBRATION/routing/equations-inputs_10yr-periods_no-caravan}
export EQUATIONS=${EQUATIONS:-$CALIBRATION/routing/equations_10yr-periods_6knots_0.05-2.5_region-size-split1000-lake}
export EQUATIONS_START_FROM=${EQUATIONS_START_FROM:-}
# each gauged basin's period and inputs (3_plan_basins.py), and basins.json in it
export BASINS_ROOT=${BASINS_ROOT:-$CALIBRATION/routing/basins-inputs_20yr}
export BASINS=${BASINS:-$BASINS_ROOT/basins.json}
# the stretch runs, a run folder per basin. pipeline.sh fits them twice: pass 1 on ERA5, pass 2 on the corrected ERA5
# starting from pass 1's fit; run_stretches.sh fits whichever STRETCHES names, from START_FROM_STRETCHES if set
export STRETCHES_PASS1=${STRETCHES_PASS1:-$CALIBRATION/routing/stretches_0.2-2.0_pass1}
export STRETCHES_PASS2=${STRETCHES_PASS2:-$CALIBRATION/routing/stretches_0.2-2.0_pass2}
export STRETCHES=${STRETCHES:-$STRETCHES_PASS1}
export START_FROM_STRETCHES=${START_FROM_STRETCHES:-}
export FORCINGS=${FORCINGS:-$ERA5}  # the runoff the stretches are fitted on
# basins fitted at once x sets each routes at once x threads each set routes on may not exceed the cores; every set
# holds its basin's 20 years of runoff in memory, about 2.8 GB a year for 80,000 ERA5 cells
export STRETCH_BASINS=${STRETCH_BASINS:-4}
export STRETCH_CONCURRENT=${STRETCH_CONCURRENT:-4}
export STRETCH_THREADS=${STRETCH_THREADS:-2}

# ----------------------------------------------------------------------------------------------------------------------
# Runoff calibration, 3_runoff_calibration/run_production.sh
# ----------------------------------------------------------------------------------------------------------------------
export RUNOFF_WORK=${RUNOFF_WORK:-$CALIBRATION/runoff}  # inputs, losses, trials, responses
export RUNOFF_INPUTS=${RUNOFF_INPUTS:-$RUNOFF_WORK/inputs}
export RUNOFF_TRIAL=${RUNOFF_TRIAL:-production_T61-event-loss_river-losses_all-years}
export RUNOFF_JOBS=${RUNOFF_JOBS:-28}  # basins trained at once
export RUNOFF_GIANT_JOBS=${RUNOFF_GIANT_JOBS:-6}  # of the 40 heaviest basins, trained at once; set by memory
# the network the correction is trained against: k, x and topology. pipeline.sh sets it to pass 1's network
export RUNOFF_NETWORK=${RUNOFF_NETWORK:-$ROUTING/global/network.parquet}
# ERA5 corrected by the trained model, which pass 2 of the stretches is fitted on. Not published (see the spec)
export CORRECTED_ERA5=${CORRECTED_ERA5:-$CALIBRATION/forcings/era5_corrected_$RUNOFF_TRIAL}
export CORRECT_FIRST=${CORRECT_FIRST:-1940}
export CORRECT_LAST=${CORRECT_LAST:-2024}
export CORRECT_JOBS=${CORRECT_JOBS:-4}

# ----------------------------------------------------------------------------------------------------------------------
# Lake calibration. No script exists yet; pipeline.sh stops at it unless SKIP_LAKES=1. Its expected output, one table per
# pass of riverId, muskingumK, muskingumX for the lake reaches, overrides the stretches in 5_routing_parameters.py
# ----------------------------------------------------------------------------------------------------------------------
export LAKES_PASS1=${LAKES_PASS1:-$CALIBRATION/routing/lakes_pass1}
export LAKES_PASS2=${LAKES_PASS2:-$CALIBRATION/routing/lakes_pass2}
export SKIP_LAKES=${SKIP_LAKES:-0}

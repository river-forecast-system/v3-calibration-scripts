#!/usr/bin/env bash
# The whole calibration, from the published hydrography to the routing folder and the runoff models:
#
#   inputs              the reference routing network, which every other routing file follows row for row, and the
#                       grid weights of every forcing: ERA5, ERA5-Land, IFS O1280
#   baseline routing    every river's k from the regional equations of config/routing_equations.json
#   routing, pass 1     the stretches fitted on ERA5 and the lakes (NOT WRITTEN YET, see below)
#                       -> routing/{region=<id>,global}/network_pass1.parquet
#   runoff, ERA5        the ERA5 correction trained against network_pass1, ERA5 corrected with it, its videos
#   runoff, ERA5-Land   the same for ERA5-Land
#   routing, pass 2     (ROUTING_PASS2=1) the stretches and lakes refitted on the corrected ERA5
#                       -> routing/{region=<id>,global}/network.parquet
#
# The routing already fitted is kept unless REFIT_ROUTING=1: the regional equations are read from
# config/routing_equations.json, and the stretches of pass 1 from STRETCHES_PASS1. With REFIT_ROUTING=1 the equations
# are fitted again, starting from config/routing_equations.json, into EQUATIONS_RUN, and the stretches of pass 1 are
# fitted on top of them; copy EQUATIONS_RUN/best.json to config/routing_equations.json to make the refit the baseline.
#
# Every step skips what it has already written, so running this again continues where it stopped; a file is only
# rebuilt once you delete it. Settings come from config.sh, and each keeps a value already set in the environment:
#
#   SKIP_LAKES=1 ./pipeline.sh
#   SKIP_LAKES=1 REFIT_ROUTING=1 ./pipeline.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source config.sh

step() { printf '\n==================== %s  %s\n' "$(date '+%F %T')" "$*"; }

need() {  # file, what makes it
  [ -e "$1" ] || { echo "missing $1: $2" >&2; exit 1; }
}

# every basin of basins.json has a finished run (celerity.parquet) in the stretches folder $1. routing_parameters.py
# gives an unfinished basin its baseline without complaint, so the pipeline stops here instead, unless told not to
check_stretches() {
  local missing
  missing=$($PYTHON -c "
import json, pathlib, sys
plan, runs = json.load(open('$BASINS')), pathlib.Path(sys.argv[1])
print(sum(not (runs / (pathlib.Path(b['inputs']).name + '_stretches') / 'celerity.parquet').exists() for b in plan.values()))
" "$1")
  if [ "$missing" -gt 0 ]; then
    echo "$missing basins have no finished stretch run in $1; see the logs there" >&2
    [ "${ALLOW_UNFITTED_BASINS:-0}" = 1 ] || exit 1
    echo "ALLOW_UNFITTED_BASINS=1: they keep their baseline routing" >&2
  fi
}

# the lake calibration of one pass: $1 its output folder, $2 the forcings, $3 the stretches it builds on. No script
# exists yet. When it does, it writes $1/lakes.parquet (riverId, muskingumK, muskingumX of the lake reaches), which
# routing_parameters.py lays over the stretches
lakes() {
  local out=$1 forcings=$2 stretches=$3
  if [ -f "$out/lakes.parquet" ]; then echo "$out/lakes.parquet exists, kept"; return; fi
  if [ ! -f routing_calibration/lake_routing.py ]; then
    if [ "$SKIP_LAKES" = 1 ]; then echo "SKIP_LAKES=1: lakes keep the stretches' and the baseline's k"; return; fi
    echo "routing_calibration/lake_routing.py does not exist yet; run with SKIP_LAKES=1 to go on without it" >&2
    exit 1
  fi
  $PYTHON routing_calibration/lake_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
    --forcings "$forcings" --gauges "$GAUGE_DB" --equations "$ROUTING_EQUATIONS" --stretches "$stretches" --out "$out"
}

lakes_arg() {  # the --lakes option of routing_parameters.py, when the lake calibration of $1 wrote one
  [ -f "$1/lakes.parquet" ] && echo "--lakes $1/lakes.parquet" || true
}

need "$HYDROGRAPHY/global/metadata.parquet" "the published hydrography (HYDROGRAPHY)"
need "$ERA5" "the hourly ERA5 runoff, <year>.zarr (ERA5)"
need "$GAUGE_DB" "the gauge database (GAUGE_DB)"
need "$ROUTING_EQUATIONS" "the regional equations (ROUTING_EQUATIONS)"
mkdir -p "$ROUTING" "$CALIBRATION"

##################### inputs: routing/region=<id>/routing_reference.parquet and gridweights_<grid>_<id>.*
step "reference routing"
$PYTHON inputs/reference_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING"

step "grid weights"
# ERA5's weights are needed by everything after; the other two only by their runs and the forecasts, so a missing sample
# file of theirs skips them with a warning (run again once it exists)
need "$ERA5_GRID" "a sample ERA5 file (ERA5_GRID)"
$PYTHON inputs/gridweights_regular.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --name ERA5 --grid "$ERA5_GRID"
if [ -e "$ERA5LAND_GRID" ]; then
  $PYTHON inputs/gridweights_regular.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --name ERA5Land --grid "$ERA5LAND_GRID"
else echo "WARNING: no ERA5-Land sample file $ERA5LAND_GRID (ERA5LAND_GRID): its weights skipped" >&2; fi
if [ -e "$IFS_GRIB" ]; then
  $PYTHON inputs/gridweights_reduced.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --grib "$IFS_GRIB"
else echo "WARNING: no IFS O1280 sample file $IFS_GRIB (IFS_GRIB): its weights skipped" >&2; fi

##################### routing, pass 1, on ERA5
if [ "$REFIT_ROUTING" = 1 ]; then
  step "regional equations, refitted from $ROUTING_EQUATIONS: $EQUATIONS_RUN"
  $PYTHON routing_calibration/regional_equations.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
    --forcings "$ERA5" --gauges "$GAUGE_DB" --exclude-providers CARAVAN \
    --inputs "$EQUATIONS_INPUTS" --run "$EQUATIONS_RUN" --start-from "$ROUTING_EQUATIONS"
  need "$EQUATIONS_RUN/best.json" "regional_equations.py did not finish"
  echo "the refit is in $EQUATIONS_RUN/best.json; copy it to $ROUTING_EQUATIONS to make it the baseline"
fi

step "baseline routing from $ROUTING_EQUATIONS: routing_baseline.parquet"
$PYTHON routing_calibration/baseline_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
  --equations "$ROUTING_EQUATIONS"

if [ "$REFIT_ROUTING" = 1 ]; then
  step "basin plan: $BASINS"
  $PYTHON routing_calibration/plan_basins.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --gauges "$GAUGE_DB" \
    --exclude-providers CARAVAN --counts "$EQUATIONS_INPUTS" --root "$BASINS_ROOT"

  step "stretches, pass 1: $STRETCHES_PASS1"
  STRETCHES="$STRETCHES_PASS1" START_FROM_STRETCHES='' FORCINGS="$ERA5" routing_calibration/run_stretches.sh
else
  step "stretches, pass 1: kept from $STRETCHES_PASS1 (REFIT_ROUTING=1 fits them again)"
fi
check_stretches "$STRETCHES_PASS1"

step "lakes, pass 1: $LAKES_PASS1"
lakes "$LAKES_PASS1" "$ERA5" "$STRETCHES_PASS1"

step "pass 1 routing: network_pass1.parquet"
# shellcheck disable=SC2046
$PYTHON routing_calibration/routing_parameters.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
  --stretches "$STRETCHES_PASS1" --name network_pass1.parquet $(lakes_arg "$LAKES_PASS1")
need "$ROUTING/global/network_pass1.parquet" "routing_parameters.py did not write the global file"

##################### the runoff corrections, trained against pass 1's routing
step "runoff correction, ERA5"
$PYTHON runoff_calibration/era5.py

step "runoff correction, ERA5-Land"
if [ -e "$ERA5LAND" ] && [ -e "$ROUTING/global/gridweights_ERA5Land_global.parquet" ]; then
  $PYTHON runoff_calibration/era5land.py
else echo "WARNING: no ERA5-Land runoff $ERA5LAND (inputs/download_era5land.py, era5land_zarr.py) or weights: skipped" >&2; fi

##################### routing, pass 2, on the corrected ERA5
if [ "$ROUTING_PASS2" = 1 ]; then
  step "stretches, pass 2: $STRETCHES_PASS2"
  STRETCHES="$STRETCHES_PASS2" START_FROM_STRETCHES="$STRETCHES_PASS1" FORCINGS="$CORRECTED_ERA5" \
    routing_calibration/run_stretches.sh
  check_stretches "$STRETCHES_PASS2"

  step "lakes, pass 2: $LAKES_PASS2"
  lakes "$LAKES_PASS2" "$CORRECTED_ERA5" "$STRETCHES_PASS2"

  step "the published routing: network.parquet"
  # shellcheck disable=SC2046
  $PYTHON routing_calibration/routing_parameters.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
    --stretches "$STRETCHES_PASS2" $(lakes_arg "$LAKES_PASS2")
  need "$ROUTING/global/network.parquet" "routing_parameters.py did not write the global file"
fi

step "done"
echo "routing folder: $ROUTING"
echo "runoff models:  $CALIBRATION/runoff/trials/ and $CALIBRATION/runoff_era5land/trials/"

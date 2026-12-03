#!/usr/bin/env bash
# The whole calibration, from the published hydrography to the routing folder and the runoff model weights:
#
#   1. the reference routing network, which every other routing file follows row for row
#   2. the grid weights of every forcing: ERA5, ERA5-Land, IFS O1280
#   3. river routing calibration, pass 1 on ERA5: regional equations, baseline, basin plan, stretches
#   4. lake routing calibration, pass 1                                    (NOT WRITTEN YET, see below)
#      -> routing/{region=<id>,global}/network_pass1.parquet
#   5. the runoff correction (machine learning), trained against network_pass1, then ERA5 corrected with it
#   6. river and lake routing calibration again, pass 2, on the corrected ERA5, each basin starting from its pass 1 fit
#      -> routing/{region=<id>,global}/network.parquet, the published Routing Parameters
#
# Every step skips what it has already written, so running this again continues where it stopped; a file is only
# rebuilt once you delete it. Settings come from config.sh, and each keeps a value already set in the environment:
#
#   ./pipeline.sh
#   SKIP_LAKES=1 RUNOFF_JOBS=16 ./pipeline.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source config.sh

step() { printf '\n==================== %s  %s\n' "$(date '+%F %T')" "$*"; }

need() {  # file, what makes it
  [ -e "$1" ] || { echo "missing $1: $2" >&2; exit 1; }
}

# every basin of basins.json has a finished run (celerity.parquet) in the stretches folder $1. 5_routing_parameters.py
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
# 5_routing_parameters.py lays over the stretches
lakes() {
  local out=$1 forcings=$2 stretches=$3
  if [ -f "$out/lakes.parquet" ]; then echo "$out/lakes.parquet exists, kept"; return; fi
  if [ ! -f 2_routing_calibration/6_lake_routing.py ]; then
    if [ "$SKIP_LAKES" = 1 ]; then echo "SKIP_LAKES=1: lakes keep the stretches' and the baseline's k"; return; fi
    echo "2_routing_calibration/6_lake_routing.py does not exist yet; run with SKIP_LAKES=1 to go on without it" >&2
    exit 1
  fi
  $PYTHON 2_routing_calibration/6_lake_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
    --forcings "$forcings" --gauges "$GAUGE_DB" --base "$EQUATIONS" --stretches "$stretches" --out "$out"
}

lakes_arg() {  # the --lakes option of 5_routing_parameters.py, when the lake calibration of $1 wrote one
  [ -f "$1/lakes.parquet" ] && echo "--lakes $1/lakes.parquet" || true
}

need "$HYDROGRAPHY/global/metadata.parquet" "the published hydrography (HYDROGRAPHY)"
need "$ERA5" "the hourly ERA5 runoff, <year>.zarr (ERA5)"
need "$GAUGE_DB" "the gauge database (GAUGE_DB)"
mkdir -p "$ROUTING" "$CALIBRATION"

##################### 1. the reference network: routing/region=<id>/routing_reference.parquet
step "1. reference routing"
$PYTHON 1_inputs/1_reference_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING"

##################### 2. grid weights: routing/region=<id>/gridweights_<grid>_<id>.nc (+ .parquet for the regular grids)
step "2. grid weights"
# ERA5's weights are needed by everything after; the other two only by the forecasts, so a missing sample file of
# theirs skips them with a warning (run again once it exists)
need "$ERA5_GRID" "a sample ERA5 file (ERA5_GRID)"
$PYTHON 1_inputs/2_gridweights_regular.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --name ERA5 --grid "$ERA5_GRID"
if [ -e "$ERA5LAND_GRID" ]; then
  $PYTHON 1_inputs/2_gridweights_regular.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --name ERA5Land --grid "$ERA5LAND_GRID"
else echo "WARNING: no ERA5-Land sample file $ERA5LAND_GRID (ERA5LAND_GRID): its weights skipped" >&2; fi
if [ -e "$IFS_GRIB" ]; then
  $PYTHON 1_inputs/3_gridweights_reduced.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --grib "$IFS_GRIB"
else echo "WARNING: no IFS O1280 sample file $IFS_GRIB (IFS_GRIB): its weights skipped" >&2; fi

##################### 3. river routing calibration, pass 1, on ERA5
step "3a. regional equations: $EQUATIONS"
start_from=()
[ -n "$EQUATIONS_START_FROM" ] && start_from=(--start-from "$EQUATIONS_START_FROM")
$PYTHON 2_routing_calibration/1_regional_equations.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
  --forcings "$ERA5" --gauges "$GAUGE_DB" --exclude-providers CARAVAN \
  --inputs "$EQUATIONS_INPUTS" --run "$EQUATIONS" ${start_from[@]+"${start_from[@]}"}
need "$EQUATIONS/best.json" "1_regional_equations.py did not finish"

step "3b. baseline routing: routing_baseline.parquet"
$PYTHON 2_routing_calibration/2_baseline_routing.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --equations "$EQUATIONS"

step "3c. basin plan: $BASINS"
$PYTHON 2_routing_calibration/3_plan_basins.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" --gauges "$GAUGE_DB" \
  --exclude-providers CARAVAN --counts "$EQUATIONS_INPUTS" --root "$BASINS_ROOT"

step "3d. stretches, pass 1: $STRETCHES_PASS1"
STRETCHES="$STRETCHES_PASS1" START_FROM_STRETCHES='' FORCINGS="$ERA5" 2_routing_calibration/run_stretches.sh
check_stretches "$STRETCHES_PASS1"

##################### 4. lake routing calibration, pass 1
step "4. lakes, pass 1: $LAKES_PASS1"
lakes "$LAKES_PASS1" "$ERA5" "$STRETCHES_PASS1"

step "4b. pass 1 routing: network_pass1.parquet"
# shellcheck disable=SC2046
$PYTHON 2_routing_calibration/5_routing_parameters.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
  --stretches "$STRETCHES_PASS1" --name network_pass1.parquet $(lakes_arg "$LAKES_PASS1")
need "$ROUTING/global/network_pass1.parquet" "5_routing_parameters.py did not write the global file"

##################### 5. the runoff correction, trained against pass 1's routing, then ERA5 corrected with it
step "5. runoff correction: $RUNOFF_WORK/trials/$RUNOFF_TRIAL"
RUNOFF_NETWORK="$ROUTING/global/network_pass1.parquet" 3_runoff_calibration/run_production.sh
need "$RUNOFF_WORK/trials/$RUNOFF_TRIAL/runoff_correction.pt" "4_export.py did not write it"

step "5b. corrected ERA5 $CORRECT_FIRST-$CORRECT_LAST: $CORRECTED_ERA5"
mkdir -p "$CORRECTED_ERA5"
$PYTHON 3_runoff_calibration/5_correct_forcings.py --model "$RUNOFF_WORK/trials/$RUNOFF_TRIAL/runoff_correction.pt" \
  --out "$CORRECTED_ERA5" --first "$CORRECT_FIRST" --last "$CORRECT_LAST" --jobs "$CORRECT_JOBS"

step "5c. difference videos, corrected - ERA5, monthly: ${CORRECTED_ERA5}_{change,relative}.mp4"
for panel in change relative; do
  [ -f "${CORRECTED_ERA5}_$panel.mp4" ] || $PYTHON 3_runoff_calibration/6_difference_video.py --raw "$ERA5" \
    --corrected "$CORRECTED_ERA5" --model "$RUNOFF_WORK/trials/$RUNOFF_TRIAL/runoff_correction.pt" \
    --first "$CORRECT_FIRST" --last "$CORRECT_LAST" --period month --panel "$panel" \
    --frames "${CORRECTED_ERA5}_frames" --out "${CORRECTED_ERA5}_$panel.mp4"
done

##################### 6. river and lake routing calibration, pass 2, on the corrected ERA5
step "6a. stretches, pass 2: $STRETCHES_PASS2"
STRETCHES="$STRETCHES_PASS2" START_FROM_STRETCHES="$STRETCHES_PASS1" FORCINGS="$CORRECTED_ERA5" \
  2_routing_calibration/run_stretches.sh
check_stretches "$STRETCHES_PASS2"

step "6b. lakes, pass 2: $LAKES_PASS2"
lakes "$LAKES_PASS2" "$CORRECTED_ERA5" "$STRETCHES_PASS2"

step "6c. the published routing: network.parquet"
# shellcheck disable=SC2046
$PYTHON 2_routing_calibration/5_routing_parameters.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
  --stretches "$STRETCHES_PASS2" $(lakes_arg "$LAKES_PASS2")
need "$ROUTING/global/network.parquet" "5_routing_parameters.py did not write the global file"

step "done"
echo "routing folder:       $ROUTING"
echo "runoff model weights: $RUNOFF_WORK/trials/$RUNOFF_TRIAL/{runoff_correction.pt,river_losses.parquet}"

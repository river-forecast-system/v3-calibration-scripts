#!/usr/bin/env bash
# Run stretches.py for every basin of basins.json (plan_basins.py), STRETCH_BASINS at once, each over its own
# period with the most gauges, on top of the regional equations of ROUTING_EQUATIONS. Each basin's run is
# $STRETCHES/<its inputs folder>_stretches, and its log beside it. A finished basin is left as it is and an interrupted
# one resumes after its last level, so running this again continues where it stopped. Settings come from config.sh.
# The runoff is $FORCINGS (ERA5 by default). With START_FROM_STRETCHES set, each basin starts from its run of the same
# name in that folder, which must be finished (celerity.parquet), as pipeline.sh's second pass does.
#
#   routing_calibration/run_stretches.sh
#   STRETCHES=<pass 2 folder> START_FROM_STRETCHES=<pass 1 folder> FORCINGS=<corrected ERA5> routing_calibration/run_stretches.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh
[ -f "$ROUTING_EQUATIONS" ] || { echo "no regional equations at ROUTING_EQUATIONS=$ROUTING_EQUATIONS" >&2; exit 1; }
[ -f "$BASINS" ] || { echo "no BASINS=$BASINS, run plan_basins.py" >&2; exit 1; }
mkdir -p "$STRETCHES"

basin() {  # name
  local name=$1 inputs start score_start end run
  read -r inputs start score_start end < <($PYTHON -c "
import json; b=json.load(open('$BASINS'))['$name']
print(b['inputs'], b['start'], b['score_start'], b['end'])")
  run=$STRETCHES/$(basename "$inputs")_stretches
  local start_from=()
  if [ -n "$START_FROM_STRETCHES" ]; then
    if [ ! -f "$START_FROM_STRETCHES/$(basename "$run")/celerity.parquet" ]; then
      echo "$name: failed, no finished run to start from in $START_FROM_STRETCHES"; return
    fi
    start_from=(--start-from "$START_FROM_STRETCHES/$(basename "$run")")
  fi
  $PYTHON routing_calibration/stretches.py --hydrography "$HYDROGRAPHY" --routing "$ROUTING" \
    --forcings "$FORCINGS" --gauges "$GAUGE_DB" --equations "$ROUTING_EQUATIONS" --inputs "$inputs" --run "$run" ${start_from[@]+"${start_from[@]}"} \
    --start "$start" --score-start "$score_start" --end "$end" \
    --celerity-min 0.2 --celerity-max 2.0 --concurrent "$STRETCH_CONCURRENT" --threads "$STRETCH_THREADS" \
    >> "$run.log" 2>&1 && echo "$name: done" || echo "$name: failed, see $run.log"
}
export -f basin
export PYTHON HYDROGRAPHY ROUTING FORCINGS GAUGE_DB ROUTING_EQUATIONS BASINS STRETCHES START_FROM_STRETCHES \
  STRETCH_CONCURRENT STRETCH_THREADS

# the biggest basins first, so they are not left running alone at the end
$PYTHON -c "
import json; b=json.load(open('$BASINS'))
print('\n'.join(sorted(b, key=lambda n: -b[n]['rivers'])))" | xargs -P "$STRETCH_BASINS" -I {} bash -c 'basin {}'

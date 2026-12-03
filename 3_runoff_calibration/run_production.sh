#!/usr/bin/env bash
# Train and export the production runoff correction: trial T61's design (T57 with the event loss), trained on every
# year 1951-2024 with the held-out blocks included, against the calibrated routing and with river losses, then export
# runoff_correction.pt and river_losses.parquet. Each step skips what it has written, so running this again continues
# where it stopped. Settings come from config.sh.
#
#   3_runoff_calibration/run_production.sh
#
# The options are T61's options.json (~/calibration-runoff/work/trials/T61_event-f1-w2) with --train-all:
#   T57: --kge-weight 1 --bound 3 --floor 20 --base-cap 1 --out-penalty 0.1 --split-cells --no-merge --skip-days
#        --mlp-bf16 --giant-gpu --river-losses <enabled gauges>, and hidden 16, steps 200, lr 0.01, penalty 1e-3,
#        patience 20 (the defaults)
#   T61: --event-weight 2 --event-quantile 0.95
set -euo pipefail
cd "$(dirname "$0")/.."
source config.sh

$PYTHON 3_runoff_calibration/1_prepare.py --jobs "$RUNOFF_JOBS"
$PYTHON 3_runoff_calibration/2_river_losses.py
$PYTHON 3_runoff_calibration/3_train.py --trial "$RUNOFF_TRIAL" --routing calibrated \
  --kge-weight 1 --event-weight 2 --event-quantile 0.95 --bound 3 --floor 20 --base-cap 1 --out-penalty 0.1 \
  --split-cells --no-merge --skip-days --mlp-bf16 --giant-gpu \
  --river-losses "$RUNOFF_WORK/losses/enabled.parquet" --train-all \
  --jobs "$RUNOFF_JOBS" --giants 40 --giant-jobs "$RUNOFF_GIANT_JOBS"
[ -f "$RUNOFF_WORK/trials/$RUNOFF_TRIAL/runoff_correction.pt" ] || $PYTHON 3_runoff_calibration/4_export.py --trial "$RUNOFF_TRIAL"

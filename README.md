# v3-calibration-scripts

The calibration of the River Forecast System v3 against observed discharge, and the routing inputs every product
routes with. From the published hydrography, the forcings and the gauge database, it writes:

1. **Routing Parameters**: `routing/region=<id>/network.parquet` and `routing/global/network.parquet`, the calibrated
   Muskingum k and x of every river, in river-route's network file.
2. **Runoff Model Weights**: `runoff_correction.pt`, the machine-learned correction of ERA5 runoff, and
   `river_losses.parquet`, the losing rivers it was trained with, which production routing must apply.
3. **Grid weights** of every forcing, in the routing folder: ERA5, ERA5-Land, and the IFS O1280 grid, which the
   ensemble forecasts (ENFO) and reforecasts (ENFH) share.

The routing folder is published beside the hydrography as `routing/`. The routing scripts
([v3-routing-scripts](https://github.com/river-forecast-system/v3-routing-scripts)) read `network.parquet` and the
grid weights from it.

Needs Python 3.14 and a local checkout of [river-route](https://github.com/rileyhales/river-route) beside this one.
`uv sync` installs both, and this project's package, `src/rfs_calibration`, which every script imports.

`config.sh` holds the settings: the data paths, and the processes each step runs on. Every setting is exported and
keeps a value already set in the environment, so a run is configured without editing the file. The Python scripts
take their paths as arguments; the `run_*.sh` scripts and `rfs_calibration.runoff.config` read them from `config.sh`.

Each step skips the files it has already written; a file is only rebuilt once you delete it. Files are written to a
temporary name and renamed into place, so an interrupted run never leaves a file that looks finished.

## The pipeline

`pipeline.sh` runs every step, in this order, with the settings of `config.sh`:

```bash
./pipeline.sh                  # everything; a rerun continues where it stopped
SKIP_LAKES=1 ./pipeline.sh     # until the lake calibration script exists
```

| # | Step | Scripts | Writes |
|---|------|---------|--------|
| 1 | Reference routing | `1_inputs/1_reference_routing.py` | `routing/*/routing_reference.parquet` |
| 2 | Grid weights | `1_inputs/2_gridweights_regular.py` (ERA5, ERA5Land), `3_gridweights_reduced.py` (O1280) | `routing/*/gridweights_*` |
| 3 | River routing, pass 1 (ERA5) | `2_routing_calibration/1_regional_equations.py`, `2_baseline_routing.py`, `3_plan_basins.py`, `run_stretches.sh` | `$EQUATIONS`, `routing/*/routing_baseline.parquet`, `$BASINS`, `$STRETCHES_PASS1` |
| 4 | Lake routing, pass 1 | `2_routing_calibration/6_lake_routing.py`, **not written yet** | `$LAKES_PASS1/lakes.parquet`, then `routing/*/network_pass1.parquet` |
| 5 | Runoff correction | `3_runoff_calibration/run_production.sh` against `network_pass1`, then `5_correct_forcings.py` | `$RUNOFF_WORK/trials/$RUNOFF_TRIAL/`, `$CORRECTED_ERA5` |
| 6 | River and lake routing, pass 2 (corrected ERA5) | `run_stretches.sh` from each basin's pass 1 fit, the lake step, `5_routing_parameters.py` | `$STRETCHES_PASS2`, `$LAKES_PASS2`, `routing/*/network.parquet` |

The regional equations and the baseline are fitted once, on ERA5; pass 2 refits the stretches and lakes only. The
runoff correction is trained against pass 1's routing (`RUNOFF_NETWORK`), so the published `network.parquet` is not
the routing it was trained with. The pipeline stops when a basin's stretch run did not finish, which
`5_routing_parameters.py` would otherwise give its baseline silently; `ALLOW_UNFITTED_BASINS=1` lets it go on.

Each script can still be run alone; its docstring gives its command.

The calibration phases calibrated routing once, on uncorrected ERA5, and found that alternating routing and runoff
calibration added nothing. Pass 2 of `pipeline.sh` is that alternation; compare its stretch scores with pass 1's
before relying on it.

## 1_inputs

- `1_reference_routing.py`: `routing_reference.parquet`, the network of each region in riverIndex order with the
  reference k (Length / 0.5 m/s) and x (0.2). Every other file of the routing folder follows its rows: nothing in the
  router matches a weight table to the network by id. No product routes with its k; it is what every fit is compared
  with. The hydrography carries no routing parameters.
- `2_gridweights_regular.py`: the weights on a regular latitude-longitude grid, named by `--name`, as netCDF and as
  the parquet copy jsrr reads. On the old v3 hydrography it gives the published ERA5 weights exactly.
- `3_gridweights_reduced.py`: the weights on the reduced gaussian grid of ECMWF GRIB files, named for the grid,
  `O1280` for the 9 km IFS. ENFO and ENFH are both on O1280, so one file serves both.
- `sample_grids/` (at the repository root): the sample grids the weights were made on when the hydrography pipeline (tdxhydro-postprocessing) made
  them. `era5_721x1440.nc` is ERA5's 0.25 degree grid and serves as `--grid` for the ERA5 weights. The other two are
  the grids of earlier versions, which v3 does not use: GLDAS's 0.25 degree grid, and IFS 48r1 interpolated to a
  regular 2560x5120 grid, where v3 routes the IFS on its native O1280 grid. ERA5-Land and O1280 have no sample here:
  give `--grid` any ERA5-Land file and `--grib` any IFS GRIB file.

## 2_routing_calibration

The method the four calibration phases settled on, x fixed at 0.2:

1. `1_regional_equations.py` fits the regional equations: celerity piecewise linear in log10 drainage area, with knots
   at 10 to 10^6 km2, times multipliers by TDX-Hydro region and size and one for lakes, each region scored over its own
   10-year period with the most gauges. Phase 4 fit RFS v3's with it (`calibrate_k_search_periods.py`).
2. `2_baseline_routing.py` gives every river the k of the equations: `routing_baseline.parquet`. It is the routing of
   every river upstream of no gauge. From the phase 4 fit it reproduces the prototype's `regional-P13` table exactly.
3. `3_plan_basins.py` gives each gauged terminal watershed its 20-year period with the most gauges, and prepares its
   gauges, network and grid weights (`basins.json`).
4. `4_stretches.py`, run for every basin by `run_stretches.sh`, fits one celerity multiplier for each gauge's
   inter-gauge stretch, from upstream down, never letting any gauge's KGE fall (`calibrate_watersheds.py` of phases 3
   and 4), with celerity held to 0.2-2.0 m/s.
5. `5_routing_parameters.py` writes `network.parquet`: each basin's fitted k where it has one, the baseline elsewhere.

`src/rfs_calibration/routing/common.py` holds what these share, moved from the experiment scripts they imported it
from, and `gauge_db.py` reads the gauge database (DuckDB or SQLite).

## experiments/routing

The experiment scripts of the four routing calibration phases, as they were in rfs-v3-scripts'
`1_prepare_inputs/5_routing_calibration`, kept for the record and to rerun the phases. They import each other and their
own `gauge_db.py` from this folder, so run them from the repository root as `python experiments/routing/<script>.py`.
`calibrate_k_search_periods.py` became `1_regional_equations.py` and `calibrate_watersheds.py` became `4_stretches.py`;
the others are the fits the phases tried and compared (k and x together, x alone, incremental k, region forms and
equations) and the scoring and validation scripts (`compare_kge.py`, `evaluate_fits.py`, `validate_era5.py`).

## 3_runoff_calibration

The runoff correction of trial T61, the design of T57 with the event loss, trained on every year 1951-2024
(`--train-all`), against the calibrated routing and with river losses. `run_production.sh` runs every step:

1. `1_prepare.py`: the gauges, every river's ERA5 weights, observed discharge, daily ERA5, and the basins.
2. `2_river_losses.py`: the reaches between nested gauges, what each loses, and the losing gauges the training may
   give a loss to (`losses/enabled.parquet`).
3. `3_train.py`: one 16-unit MLP per gauge's area, `d' = d exp(m) + mu base`, trained level by level from upstream on
   |ME| + RMSE + (1 - KGE) + 2 (1 - soft F1 above the 95th percentile). Losing rivers give up `min(p(t) Q, cap)`,
   fitted to the gauges before the runoff model trains.
4. `4_export.py`: `runoff_correction.pt` and `river_losses.parquet`.
5. `5_correct_forcings.py`: corrected ERA5 `<year>.zarr` stores, which river-route routes as ordinary forcing files.

`src/rfs_calibration/runoff` is the production part of rfs-lsm, the package the prototype (`~/calibration-runoff`) was
moved into. Its research modules (evaluation reports and figures, the forecast experiments, conflicts, feature
importance) stay in rfs-lsm.

## Not yet settled

- **River-route does not apply river losses.** A correction trained with them gives the flows it was trained to only
  where routing takes the same losses, which `river_losses.parquet` lists. Until river-route can, the losing rivers
  are over-predicted.
- **The production model has no held-out score.** It trains on every year; T61's held-out scores are its design's.
- **About 39% of routed land drains to no fitted gauge** and is not corrected.
- **The losing list** marks every reach with less flow below than above: 2,662 gauges, where the prototype marked
  2,491 without a recorded reason for the difference.
- **Periods.** The stretches fit each basin's 20 years with the most gauges. The phases planned longer periods (to
  1940-2024), which every routed set holds in memory, about 2.8 GB a year for 80,000 ERA5 cells.

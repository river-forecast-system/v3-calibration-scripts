# v3-calibration-scripts

The calibration of the River Forecast System v3 against observed discharge, and the routing inputs every product
routes with. From the published hydrography, the forcings and the gauge database, it writes:

1. **Routing Parameters**: `routing/region=<id>/network.parquet` and `routing/global/network.parquet`, the calibrated
   Muskingum k and x of every river, in river-route's network file.
2. **Runoff Models**: `runoff_correction.pt`, the machine-learned correction of ERA5 and of ERA5-Land runoff, and
   `river_losses.parquet`, the losing rivers each was trained with, which production routing must apply.
3. **Grid weights** of every forcing, in the routing folder: ERA5, ERA5-Land, and the IFS O1280 grid, which the
   ensemble forecasts (ENFO) and reforecasts (ENFH) share.

The routing folder is published beside the hydrography as `routing/`. The routing scripts
([v3-routing-scripts](https://github.com/river-forecast-system/v3-routing-scripts)) read `network.parquet` and the
grid weights from it.

Needs Python 3.14 and a local checkout of [river-route](https://github.com/rileyhales/river-route) beside this one.
`uv sync` installs both, and this project's package, `src/rfs_calibration`, which every script imports.

## The pipeline

`pipeline.sh` runs every step in order, with the settings of `config.sh`:

```bash
SKIP_LAKES=1 ./pipeline.sh                    # everything; a rerun continues where it stopped
SKIP_LAKES=1 REFIT_ROUTING=1 ./pipeline.sh    # and fit the routing again
```

`config.sh` holds the data paths, the switches and the processes of each step. Every setting is exported and keeps a
value already set in the environment, so a run is configured without editing the file. Each step skips the files it
has already written; a file is only rebuilt once you delete it. Files are written to a temporary name and renamed into
place, so an interrupted run never leaves a file that looks finished.

| Step | Scripts | Writes |
|------|---------|--------|
| Reference routing | `inputs/reference_routing.py` | `routing/*/routing_reference.parquet` |
| Grid weights | `inputs/gridweights_regular.py` (ERA5, ERA5Land), `inputs/gridweights_reduced.py` (O1280) | `routing/*/gridweights_*` |
| Regional equations (`REFIT_ROUTING=1`) | `routing_calibration/regional_equations.py` | `$EQUATIONS_RUN/best.json` |
| Baseline routing | `routing_calibration/baseline_routing.py` from `config/routing_equations.json` | `routing/*/routing_baseline.parquet` |
| Stretches, pass 1 (`REFIT_ROUTING=1`) | `routing_calibration/plan_basins.py`, `run_stretches.sh` (`stretches.py`) | `$BASINS`, `$STRETCHES_PASS1` |
| Lakes, pass 1 | `routing_calibration/lake_routing.py`, **not written yet** | `$LAKES_PASS1/lakes.parquet` |
| Pass 1 routing | `routing_calibration/routing_parameters.py` | `routing/*/network_pass1.parquet` |
| Runoff correction, ERA5 | `runoff_calibration/era5.py` | `$CALIBRATION/runoff/`, corrected ERA5, videos |
| Runoff correction, ERA5-Land | `runoff_calibration/era5land.py` | `$CALIBRATION/runoff_era5land/`, corrected ERA5-Land, videos |
| Pass 2 (`ROUTING_PASS2=1`) | `run_stretches.sh` from pass 1 on the corrected ERA5, lakes, `routing_parameters.py` | `routing/*/network.parquet` |

Each script can still be run alone, after `source config.sh`; its docstring gives its command.

### The routing every calibration starts from

`config/routing_equations.json` holds the regional equations: celerity piecewise linear in log10 drainage area, with
knots at 10 to 10^6 km², times a multiplier for each TDX-Hydro region and size and one for lakes, x fixed at 0.2. They
give every river its baseline k, and the stretch calibration multiplies their celerity. They are the fit of
`regional_equations.py` from calibration phase 4 (`equations_10yr-periods_6knots_0.05-2.5_region-size-split1000-lake`),
and the baseline built from them is the `routing_baseline.parquet` in use, k for k.

By default the pipeline keeps the routing already fitted: the baseline from this file and the pass 1 stretches in
`STRETCHES_PASS1`, which give `network_pass1.parquet`, the routing both runoff models are trained against. Repeating the
fits changes the routing little if at all. `REFIT_ROUTING=1` fits the equations again, starting from this file, into
`EQUATIONS_RUN`, and the stretches on top of them; copying `EQUATIONS_RUN/best.json` to `config/routing_equations.json`
makes the refit the baseline from then on.

## inputs

- `reference_routing.py`: `routing_reference.parquet`, the network of each region in riverIndex order with the
  reference k (Length / 0.5 m/s) and x (0.2). Every other file of the routing folder follows its rows: nothing in the
  router matches a weight table to the network by id. No product routes with its k; it is what every fit is compared
  with. The hydrography carries no routing parameters.
- `gridweights_regular.py`: the weights on a regular latitude-longitude grid, named by `--name`, as netCDF and as
  the parquet copy jsrr reads. On the old v3 hydrography it gives the published ERA5 weights exactly.
- `gridweights_reduced.py`: the weights on the reduced gaussian grid of ECMWF GRIB files, named for the grid,
  `O1280` for the 9 km IFS. ENFO and ENFH are both on O1280, so one file serves both.
- `download_era5land.py`, `era5land_zarr.py`: ERA5-Land runoff from the Copernicus data store, as one hourly
  `<year>.zarr` per year, the form river-route and the runoff calibration read.
- `sample_grids/` (at the repository root): a sample file of each grid the weights are made on, the defaults of
  `config.sh`:
  - `era5_721x1440.nc`: ERA5's 0.25 degree grid, `--grid` for the ERA5 weights.
  - `era5land_1801x3600.nc`: ERA5-Land's 0.1 degree grid, the first hour of 2000's runoff, `--grid` for the ERA5-Land
    weights.
  - `ifs_o1280.grib`: the first message of an ENFO file with its values set to 0, `--grib` for the O1280 weights. ENFO
    and ENFH are both on O1280, so it serves both.
  - `GLDAS_600x1440.nc` and `ifs_48r1_2560x5120.nc`: grids of earlier versions, which v3 does not use.

## routing_calibration

The method the four calibration phases settled on, x fixed at 0.2:

1. `regional_equations.py` fits the regional equations, each region scored over its own 10-year period with the most
   gauges, and writes `best.json`, the form of `config/routing_equations.json`.
2. `baseline_routing.py` gives every river the k of the equations: `routing_baseline.parquet`, the routing of every
   river upstream of no gauge.
3. `plan_basins.py` gives each gauged terminal watershed its 20-year period with the most gauges, and prepares its
   gauges, network and grid weights (`basins.json`).
4. `stretches.py`, run for every basin by `run_stretches.sh`, fits one celerity multiplier for each gauge's
   inter-gauge stretch, from upstream down, never letting any gauge's KGE fall, with celerity held to 0.2-2.0 m/s.
5. `routing_parameters.py` writes the network: each basin's fitted k where it has one, the baseline elsewhere, and the
   lake table over both when there is one.

`src/rfs_calibration/routing/common.py` holds what these share, and `gauge_db.py` reads the gauge database (DuckDB or
SQLite).

## runoff_calibration

`era5.py` and `era5land.py` are the two production runs, every setting written out: the prepared inputs, the losing
gauges, the training of every basin, the export, the corrected forcings and the videos of the change. They differ only
in how grid cells are assigned to models (ERA5 split cells; ERA5-Land whole cells with blend 0.05) and in the baseflow
cap (1 and 2). `era5.py`'s trial is the ERA5 model in use, which earlier code trained; this code trains the same
weights, so the finished trial is kept.

`src/rfs_calibration/runoff` is the model, one module per component:

| Module | What it prepares |
|---|---|
| `config` | paths, training options, compute settings, the days and the held-out blocks |
| `inputs` | the prepared inputs of a work folder |
| `basins` | one basin's arrays and its gauged areas |
| `routing` | river-route's kernels over runoff in memory, with losing rivers; impulse responses |
| `responses` | a basin's cached responses, FFT routing, exact hourly routing |
| `features` | the network's 25 inputs, shared by training and production |
| `model` | the initial parameters and the bounded correction |
| `loss` | the per-gauge training loss |
| `river_losses` | losing gauges, their per-basin fit, their spread along each reach |
| `training` | one basin's areas, trained level by level |
| `scores` | KGE and event counts at every gauge |
| `trial` | every basin over a process pool, and the merge |
| `production` | the model file, its export, corrected forcings |
| `video` | videos of the corrected minus the raw forcings |

`docs/runoff-specification.html` describes the model, its training, and how its design was chosen. Production routing
must apply `river_losses.parquet` to the corrected runoff.

## Not in this repository's history

`experiments/` holds the experiment scripts of the routing phases and the ERA5-Land trials. It is ignored here and
kept apart for now; `history/` holds the notes of the calibration phases.

## Not yet settled

- **River-route does not apply river losses.** A correction trained with them gives the flows it was trained to only
  where routing takes the same losses, which `river_losses.parquet` lists. Until river-route can, the losing rivers
  are over-predicted.
- **The production models have no held-out score.** They train on every year; their designs' held-out scores are in
  the specification.
- **About 39% of routed land drains to no fitted gauge** and is not corrected.
- **Lakes and reservoirs.** The lake step has no script yet (`SKIP_LAKES=1`).
- **Periods.** The stretches fit each basin's 20 years with the most gauges. The phases planned longer periods (to
  1940-2024), which every routed set holds in memory, about 2.8 GB a year for 80,000 ERA5 cells.

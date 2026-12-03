# rfs-runoff

The machine-learned runoff correction of the River Forecast System v3: one small network per gauged area, trained so
that river-route's discharge from the corrected runoff matches observed discharge. `docs/specification.html` describes
the model, its training, and how its design was chosen.

Needs Python 3.14 and a checkout of [river-route](https://github.com/rileyhales/river-route) two folders up
(`../../river-route`, as in the calibration repository); `uv sync` installs both.

## The production runs

Each script is the whole run, every setting written out:

```bash
python scripts/era5.py        # ERA5, split cells, baseflow cap 1, corrected 1940-2024
python scripts/era5land.py    # ERA5-Land, whole cells with blend 0.05, baseflow cap 2, corrected 1950-2025
```

They read `DATA_ROOT` (default `~/data/rfsv3`), and `ERA5` and `GAUGE_DB` where those live elsewhere, and need the
calibration repository's routing folder first: `routing/global/network_pass1.parquet` and the grid weights. Every step
skips what it has written, so a stopped run continues when started again.

| Step | Call | Writes, in the work folder |
|---|---|---|
| Inputs | `inputs.prepare` | `inputs/`: cells, gauges, observed discharge, daily runoff, river weights, basins |
| Losing gauges | `river_losses.find_losing_gauges` | `losses/`: reaches between gauges, the gauges that may lose water |
| Training | `trial.train` | `trials/<trial>/`: each basin's scores, event counts, weights; the merged `correction.npz` |
| Export | `production.export` | `trials/<trial>/runoff_correction.pt`, `river_losses.parquet` |
| Forcings | `production.correct_forcings` | one corrected `<year>.zarr` per year |
| Videos | `video.difference_videos` | beside the corrected forcings: the monthly change in mm and %, and its mean for each calendar month, each with a csv of its numbers (needs ffmpeg) |

Production routing must apply `river_losses.parquet` to the corrected runoff.

## Modules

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

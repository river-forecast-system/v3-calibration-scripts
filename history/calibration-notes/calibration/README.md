# Calibration of Muskingum k and x, phase 1: one global set of equations

Start with `SUMMARY.md` (what was done, every result, and what it means). `PROMPT.txt` holds the prompts and ideas that
began and steered this phase. `FITS.md` lists the fitted equations of every fit (regenerate it with
`analysis-scripts/summarize_fits.py ~/calibration`). Phases 2 and 3 continue in `~/calibration-phase2-x` and
`~/calibration-phase3-watersheds`.

**Best fit: `fits/2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake` (P13)**, 0.864 days of mean
absolute lag on held-out 2004–2007 against the baseline's 1.143.

## Layout

| Folder | What it holds |
|---|---|
| `inputs/<period>/` | Gauges (`gauges/`), the network upstream of them, and its grid weights, for one scored period, shared by every run of that period |
| `fits/<period>_<what>/` | One fit each: `arguments.json`, `best.json` (the coefficients), `history.csv`, gauge scores, and for search fits `validation.json` |
| `validation/<period>_<what>/` | Fits of `calibrate_k_x.py` scored on years they were not fitted to |
| `kge/<period>_<what>/` | KGE, NSE, r, and the daily discharge at every gauge of the baseline against a fit, with hydrograph sheets |
| `figures/P13/` | Celerity by area, timing error by area, lag distributions, and regional multipliers of the best fit |
| `analysis-scripts/` | The analysis and plotting scripts, and the shell sequences that ran the fits |
| `analysis-results/` | Per-gauge tables of the KGE breakdowns |
| `logs/` | The logs of every run |
| `set-aside/` | A byte-identical copy of `inputs/2000-2003`, kept rather than deleted |

## Names of the search fits (`calibrate_k_search.py`)

`<period>_search_<knots>knots_<celerity bounds>[_finegrid]_<factors>`: `region` is one multiplier per TDX-Hydro region,
`region-size` one per region and size of river (`split<km²>` gives the dividing area, 10,000 km² when absent), `3sizes`
two dividing areas, `<n>gauges` the fewest gauges a region is fitted at, `climate` and `lake` the other multipliers.
Fits ending `_loss-lag-plus-1-minus-r` minimized lag plus 1 − correlation by mistake rather than timing alone.

## Runs made before the reorganization

| Folder | Was |
|---|---|
| `fits/2000-2004_5coef_spinup-from-1999-01` | `calibration/run-20261015-182758` |
| `fits/2000-2004_5coef_spinup-from-1999-07` | `calibration/run-20261015-184649` |
| `fits/2000-2003_5coef_celerity-0.3-1.25` | `calibration-4yr/run-20261015-185846` |
| `fits/2000-2003_grid15_2coef_gauges-1000km2` | `calibration-4yr/run-20261015-203308` |
| `fits/2000-2003_squared_gauges-1000km2` | `calibration-4yr/run-20261015-204349` |
| `fits/2000-2003_squared_gauges-100km2` | `calibration-4yr/run-20261015-205807`, later named `…_RECOMMENDED` |
| `validation/2004-2007_gauges-1000km2` | `calibration-validation-2004/run-20261015-205638` |
| `validation/2004-2007_gauges-100km2` | `calibration-validation-2004/run-20261015-210546` |
| `kge/2000-2003_stabilized` | `calibration-kge-2000-2003/run-20261015-211710` |
| `kge/2000-2003_fixed-3600s` | `calibration-kge-2000-2003/run-20261015-213147` |

Those runs name the fits they evaluated by these old IDs in their `arguments.json`, `evaluation.json`, and the columns of
their gauge scores (such as `run-20261015-205807_lag`).

## Running more

Every script takes `--inputs` (a folder of prepared inputs, built the first time) and `--run` (a new folder named for
what the run is; it must not exist, and nothing is replaced). See section 8 of `SUMMARY.md`.

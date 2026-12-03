# Phase 1: global calibration of Muskingum k (and x) for river-route

October 14–17, 2026. Everything in this folder (`~/calibration`) is the first phase of calibrating the routing parameters
of the GEOGloWS v3 river network (`~/river-forecast-system-v3`) with `river-route`. Its goal was one set of equations,
used everywhere, that gives every river a k and an x from its attributes and minimizes the timing error of routed
discharge at the gauges. Phases 2 (x, attenuation) and 3 (watershed by watershed) continue in
`~/calibration-phase2-x` and `~/calibration-phase3-watersheds`.

The prompts that started and steered this phase are in `PROMPT.txt`. The fitted equations of every fit are in
`FITS.md`, the folder layout in `README.md`.

---

## 1. Result in one paragraph

The best fit, **P13** (`fits/2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake`), lowers the mean
absolute timing error of daily discharge at 5,892 gauges on held-out years 2004–2007 from **1.143 days** (the v3
network's 0.5 m/s everywhere, x = 0.2) to **0.864 days (−24%)**. Its celerity is a piecewise line in log drainage area
that rises from 0.32 m/s at 10 km² to 1.53 m/s at 10,000 km² and falls to 0.47 m/s at 1,000,000 km², with a multiplier
per TDX-Hydro region for rivers below and above 1,000 km² and a multiplier of 0.045 for lake reaches. k = reach length /
celerity and x = 0.2 everywhere. Timing improves at every size of river from 1,000 km² up (the median lag of rivers of
10,000–100,000 km² goes from 2.0 days late to −0.1), but because faster celerity attenuates less, flood peaks rise where
ERA5 runoff is already flashy, and KGE and NSE do not improve overall (median KGE 0.124 → 0.114 on 2004–2007). Fixing that
needs attenuation, which timing cannot calibrate: that is phase 2.

---

## 2. Data and machine

| What | Where | Notes |
|---|---|---|
| Global network, v3 | `~/river-forecast-system-v3/routing/global/network.parquet` | 4,899,534 rivers in DFS order, muskingumK = length / (0.5 to 0.69 m/s), muskingumX = 0.2 |
| Grid weights of ERA5 | `…/routing/global/gridweights_ERA5.nc` and `.parquet` | 7.7 million weights |
| River attributes | `…/hydrography/region=*/metadata_*.parquet` | DSContArea, USContArea, Length, areaM2, strahlerOrder, shreveOrder, TDXHydroRegion, lat, lon. **No slope or elevation.** |
| Lakes | `…/hydrography/region=*/mods/lake_edits.json` | 304 lakes merged into single short reaches (median 3.6 km), 106 in the routed network |
| Runoff | `…/forcings/era5/{1940..2024}.zarr` | hourly ERA5 `ro` in m, chunks of (whole year, 16, 16), 1940 starts at 07:00 |
| Gauges | `~/data/river-gauges.sqlite` (14.7 GB) | 35,769 locations from 154 providers; 25,041 assigned to a river; daily means taken over UTC days |

Gauges in the network with at least 365 observed days: 12,328 for 2000–2003 and 12,449 for 2004–2007. About 2,500
gauged river IDs from the database are not in the v3 network (a v2/v3 ID mismatch) and were ignored. Routing every
river upstream of a gauge is 1.85–1.94 million rivers (37% of the world) fed by about 79,500 ERA5 cells.

Machine: Apple M3 Ultra, 32 cores (24 performance), 512 GB. A 4.5-year hourly run of 1.85 million rivers takes about 2 s
per parameter set when 15 sets route at once on 2 threads each; one year of 2 sets takes about 1 s.

---

## 3. Ideas that shaped the approach

* **Gauge-by-gauge calibration is not identifiable.** A Muskingum reach is a linear filter whose mean delay is k and
  whose variance is k²(1−2x); along a path, delays and variances add. A gauge sees only sums along paths weighted by
  where runoff falls, so infinitely many sets of reach k and x give the same hydrograph. The answer is to regionalize:
  a few coefficients of equations of river attributes, shared by every river, fitted at many gauges at once.
* **Timing identifies k, not x.** The mean delay is k whatever x is, so a timing metric cannot calibrate x. Daily data
  confirmed it: fits with x anywhere from 0.05 to 0.45 scored the same.
* **Runoff errors are not routing's to fix.** Volume (KGE β) and most of the correlation come from the runoff. ERA5 runoff
  has no hillslope delay and is flashy on large rivers, which routing can only hide.
* **The timing metric.** For each gauge, the lag (−10 to +10 days) of the best Pearson correlation of observed and
  simulated daily discharge, refined between days by a parabola (`river_route.metrics.cross_correlation_lag`).
  Positive means the simulation is late. The loss is the mean absolute lag over a fixed set of gauges chosen once from
  the baseline: drainage area ≥ 100 km² (≥ 1,000 in early fits), baseline best-lag correlation ≥ 0.5, baseline lag
  inside the ±10 day window. Choosing them once keeps a set of coefficients from improving its score by dropping
  gauges.
* **Always score on years not fitted to.** Fits were made on 2000–2003 (spin up from 1999-07-01) and scored on 2004–2007
  (spin up from 2003-07-01).

---

## 4. Code added to river-route (uncommitted, in `~/code/river-route`)

### Library

| Where | What |
|---|---|
| `river_route/calibration/parameterization.py` | `Parameterization`: celerity = c_min·(c_max/c_min)^sigmoid(z), z = intercept[region] + b·log10(A/100 km²) [+ b₂·a²], x = tanh of area and length or fixed; analytic gradient through k and x. `PiecewiseParameterization`: celerity at knots of drainage area, a straight line in log area between knots, bounded, with `CelerityFactor` multipliers (bounded, or after the bounds for lakes) and unset knots for band-by-band fitting. |
| `river_route/calibration/gauges.py` | `Gauges`: reads daily means from the gauge database (averaged inside sqlite), caches to parquet. |
| `river_route/calibration/problem.py` | `HeldRunoff` (a period's gridded runoff held in memory at the cells the weights use, routed a span at a time without copying), `CalibrationProblem` (`prepare`, `simulate` from a carried channel state, `evaluate`, `gradient` by central differences, `set_gauge_weights`, any routing options), `Evaluation`, `RoutedSet`. Every set is restabilized (sub-reaches and subcycles) for its own k and x. Sets are routed from one queue of workers, one month at a time, so no core waits between spans. |
| `river_route/metrics.py` | Every metric is a compiled numba kernel; added `cross_correlation_lag` and `nash_sutcliffe_efficiency` (`nse`). |
| `river_route/network/Network.py` | `Network.with_parameters(k, x)` shares topology and routing blocks. **Bug fix:** `subcycles` takes one more subcycle where dt / (2k(1−x)) is a whole count, whose rounding left c3 at −7e−17 and made `check_validity` refuse valid rivers. |
| `river_route/network/streams.py` | `subset_network_to_rivers`: the union of many rivers' watersheds; `subset_network_to_river` now calls it. |
| `river_route/forcings/bases.py` | `GridCellRunoff` accepts cell rows at any stride, so a span of a longer array routes in place. |
| `river_route/_cli.py` | **Bug fix:** the `rr` command failed with "cannot import main" because pyproject names `river_route._cli:main` and there was no `main`. |
| `tests/test_calibration.py`, `tests/test_features.py` | 26 calibration tests and regressions for the CLI and subcycles. 254 tests pass; the tests that need the compiled C kernel cannot run on this machine. |
| `docs/api/calibration.md`, `docs/changelog.md`, `zensical.toml` | API page and changelog. |

### Scripts (`~/code/river-route/examples`)

| Script | Fits | Key options |
|---|---|---|
| `calibrate_k_x.py` | `Parameterization`: differential evolution, or `--grid N` of its two celerity coefficients; `--evaluate` scores earlier fits on other years | `--inputs`, `--run`, `--fixed-x`/`--fit-x`, `--celerity-area-squared`, `--min-area-km2`, `--theta0` |
| `calibrate_k_incremental.py` | `PiecewiseParameterization` one band of drainage area at a time, smallest first, each changing only its own rivers | `--validate-inputs`, `--compare`, `--step` |
| `calibrate_k_search.py` | `PiecewiseParameterization` by coordinate descent, with `--factors region region_size climate lake`; regions are separate basins, so every region's multiplier is fitted at once at its own gauges | `--knots`, `--celerity-min/max`, `--split-km2` (one or more), `--min-region-gauges`, `--factor-range`, `--grid-size`, `--start-from` |
| `compare_kge.py` | Routes the baseline and a fit year by year (one year of runoff in memory, state carried) and scores KGE and its parts at every gauge | `--dt-routing`, `--use-subreaches`, `--use-subcycles`, `--window` |

Every script takes `--inputs DIR` (gauges, network subset, and grid weights of one period, built once and reused) and
`--run DIR` (a new folder named for what the run is, refused if it exists). Nothing is ever overwritten.

### Analysis scripts kept here (`analysis-scripts/`)

`summarize_fits.py` writes `FITS.md`; `kge_breakdown.py`, `four_scenarios.py` (KGE, NSE, r, β, γ, ME, RMSE, peaks,
negative flows), `hydrographs.py` and `skill_sheets.py` (hydrograph sheets), `summary_figures.py` (the figures of P13),
`route_best_validation.py` (routes a fit and the baseline on held-out years with skill), `count_upstream.py` (gauge and
network sizing), `fake_rfs.py` (the small Willamette test system), and the shell sequences `refit_2004_2007.sh` and
`permutations*.sh` that ran the fits. Their logs are in `logs/`. They were written against the paths of the session's
scratchpad and of these folders, so check paths before rerunning.

### Bugs found along the way

* The loss of `calibrate_k_incremental.py` and of the first runs of `calibrate_k_search.py` silently included 1 −
  correlation (the `CalibrationProblem` default `shape_weight` 1.0). Those fits are renamed `…_loss-lag-plus-1-minus-r`;
  every later fit minimizes timing only.
* The reference solution in `tests/data/reference_solution` predates v3 (its manifest has v2 keys), so the tests that
  use it fail. A fresh package was built in the scratchpad with `tests/reference_solution.py --package …`, after
  renaming the region weights' `riverId` to `river_id`, which the builder still expects. Rebuild it the same way.

---

## 5. Chronology of fits and what each taught

Mean |lag| in days. "Held out" is 2004–2007 unless noted; gauges are those ≥ 100 km² chosen from the baseline.

### Equations of a sigmoid of area (`calibrate_k_x.py`)

| Fit | What | Fitted loss | Held-out |
|---|---|---|---|
| `2000-2004_5coef_spinup-from-1999-*` | first runs, 5 coefficients, celerity 0.1–1.0, every gauge, lag + (1−r) | stopped | |
| `2000-2003_5coef_celerity-0.3-1.25` | 5 coefficients incl. x, every gauge, lag + (1−r) | 2.804 vs 2.997 | |
| `2000-2003_grid15_2coef_gauges-1000km2` | 15×15 grid, x 0.2, gauges ≥ 1,000 km² | 1.291 vs 1.701 | 0.939 |
| `2000-2003_squared_gauges-1000km2` | + a square of log area | 1.280 vs 1.701 | 0.919 |
| `2000-2003_squared_gauges-100km2` | gauges ≥ 100 km² (was `…_RECOMMENDED`) | 0.987 vs 1.171 | 0.906 |
| `2004-2007_grid15_2coef_gauges-100km2` | fitted on 2004–2007 | 0.905 vs 1.143 | 0.990 on 2000–03 |
| `2004-2007_squared_…_from-2000-2003-best` / `_from-baseline` | refits on 2004–2007 | 0.903 / 0.905 | 0.987 / 0.993 on 2000–03 |

* The first fits barely moved the loss because most gauges carry no timing signal at a daily step (60% are under
  1,000 km²), 14% sit at the ±10 day edge (runoff or data errors), and 1 − r measures runoff. Scoring only informative
  gauges, timing only, fixed this.
* Grids show a long flat valley: daily timing pins celerity at about 0.8–1.0 m/s at 1,000 km² and 1.0–1.25 above
  10,000 km², and cannot constrain small rivers.
* Refitting on other years reproduced the fit from its own start, but an independent start reached a different curve
  scoring the same, so the curve is a family, not a point. No time-zone bias of the observations was detectable.

### Band by band (`calibrate_k_incremental.py`)

`2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r`: celerity capped at 1.1, fitted from small rivers up, each band
at its own gauges. Held out 0.924. The middle bands pressed against the cap, the largest rivers chose 0.35 m/s, and the
1,000 km² value was fixed by small gauges that barely constrain it.

### Searches with more breakpoints and physical factors (`calibrate_k_search.py`)

| # | Fit | Fitted | Held out |
|---|---|---|---|
| P1 | 10 knots, 0.05–2.5 m/s | 0.971 | 0.892 |
| P2 | + lake | 0.970 | 0.890 |
| P3 | + region | 0.946 | 0.876 |
| P4 | + region, climate, lake | 0.944 | 0.875 |
| P5 | 14 knots, 0.03–3.0 | 0.970 | 0.894 |
| P6 | 10 knots, region by size (10,000 km²), lake | 0.935 | 0.874 |
| P7 | 6 knots, region by size (10,000 km²), lake | 0.941 | 0.874 |
| P8 | region, ≥ 40 gauges, ½–2×, lake | 0.951 | 0.886 |
| P9 | region by size, ≥ 40 gauges, ½–2×, lake | 0.951 | 0.877 |
| P10 | P7 with ≥ 8 gauges, ¼–4× | 0.940 | 0.875 |
| P11 | P7 split at 3,000 km² | 0.932 | 0.867 |
| P12 | P7 split at 1,000 km² | 0.931 | 0.865 |
| **P13** | **P12 with a 41-step grid of knots** | **0.930** | **0.864** |
| P14 | 3 sizes, 300 and 3,000 km² | 0.926 | 0.872 |
| P15 | 3 sizes, 1,000 and 10,000 km² | 0.922 | 0.866 |

* Regional multipliers are the largest gain, best split by size, and better the lower the split, down to 1,000 km².
  Restricting them to regions of ≥ 40 gauges made them worse, so they hold real basin differences; a third size class
  overfits.
* More knots do not help (6 ≈ 10, 14 worse; extra knots zigzag). Lakes help a little; climate zones nothing.
* Wider bounds are used: about 1.5 m/s at 10,000 km², slower small and very large rivers. Past P13 every added freedom
  improves the fitted years and worsens the held-out ones.

### P13 by drainage area, held out

| Area km² | Gauges | Mean \|lag\| baseline → P13 | Median lag baseline → P13 |
|---|---|---|---|
| 100–1,000 | 3,074 | 0.57 → 0.54 | −0.03 → −0.07 |
| 1,000–10,000 | 2,037 | 1.26 → 1.02 | +0.53 → 0.00 |
| 10,000–100,000 | 717 | 2.90 → 1.63 | +2.00 → −0.12 |
| > 100,000 | 64 | 4.91 → 3.02 | +3.89 → +0.61 |

---

## 6. Skill beyond timing

From `kge/` (scripts `compare_kge.py`, `four_scenarios.py`, `route_best_validation.py`):

* **2000–2003, squared fit (`kge/2000-2003_stabilized`, `kge/2000-2003_fixed-3600s`)**: median KGE 0.201 → 0.197, NSE
  0.023 → 0.007, r 0.545 unchanged, β 0.840 unchanged (routing conserves mass; ERA5 volume is 16% low), γ 0.938 → 0.971,
  annual peak ratio 0.82 → 0.90 overall but 1.19 → 1.57 at 10,000–100,000 km² and 1.57 → 1.95 above.
* **Timing drives r**: across gauges, the change of |lag| explains the change of r (rank correlation −0.79). Where
  |lag| improved by a day or more, median KGE rose 0.025.
* **Peaks drive the losses**: 75% of gauges whose KGE fell lost it in γ; they had over-variable runoff (median γ 1.50),
  and faster celerity attenuates it less.
* **Stabilization does not change daily results**: routing whole at dt_routing 3600 without sub-reaches or subcycles
  leaves 43–50% of rivers with a negative coefficient yet changes every daily metric by < 0.002; 4% of gauges show
  slightly negative daily discharge on 0.01–0.04% of days. Hourly output would be needed to judge it.
* **P7 and P13 on 2004–2007 (`kge/2004-2007_*`)**: median KGE 0.124 → 0.111 (P7) and → 0.114 (P13). Hydrograph sheets of
  the largest improvements and losses by size band show the same story: improvements are floods that were days late
  arriving on time (Wardha 0.34 → 0.64 KGE, lag +5.0 → −0.4 d); losses are sharper, higher peaks than broad observed
  floods (Trinity, Escambia, Mexican gauges) and a few rivers pushed early (Paroo, Frankland).
* **The lag metric misleads gauge by gauge**: where the correlation curve is flat or has two peaks, the best lag jumps
  by many days with almost no change of hydrograph. 6% of gauges with |lag| changes over 2 days carried half of an
  early headline improvement. Judge by distributions and hydrographs, and consider an event-peak timing metric.

---

## 7. Conclusions and open problems

1. A global regionalized k improves timing by about a quarter on years it was not fitted to, mostly on rivers of
   1,000 km² and more; small rivers cannot be calibrated for timing with daily observations.
2. The best structure found is a piecewise curve of 6 knots in log area with regional multipliers by size and a lake
   multiplier. More freedom overfits.
3. Timing alone drives celerity up and attenuation down, so peaks rise where runoff is flashy, and KGE/NSE do not improve
   overall. Attenuation (x, or a peak term) is the next lever, but fitting it partly compensates runoff errors.
4. About 20 large gauges still sit at −10 days with P13: the regional multipliers make some rivers too fast.
5. Not tried: slope or floodplain attributes (not in the hydrography), hourly observations, event-based timing, the
   full 1940–2024 KGE comparison (started and cancelled), and applying P13 to the full 4.9 million river network.

---

## 8. Reproducing

```
# a search fit (inputs are built the first time a period is used)
python examples/calibrate_k_search.py --inputs ~/calibration/inputs/2000-2003 \
    --validate-inputs ~/calibration/inputs/2004-2007 --run ~/calibration/fits/<period>_<what> \
    --knots 10 100 1000 10000 100000 1000000 --factors region_size lake --split-km2 1000 \
    --factor-range 3 --factor-grid-size 15 --lake-min 0.002 --grid-size 41 --start-from <earlier fit>

# KGE of a fit against the baseline, year by year
python examples/compare_kge.py --inputs ~/calibration/inputs/<period> --run ~/calibration/kge/<period>_<what> \
    --best ~/calibration/fits/<fit> --start <spin-up start> --score-start <first scored day> --end <end> --window
```

Every fit folder holds `arguments.json` (the exact options), `best.json` (the coefficients), `history.csv`,
`gauge_scores*.parquet` (lag per gauge), and for search fits `validation.json`.

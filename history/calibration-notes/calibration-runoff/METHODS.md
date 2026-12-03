# ERA5 runoff bias correction: methods

This document describes the method as of 2026-10-22. The live trial results are in the report, [Runoff Correction Trials](https://claude.ai/artifact/CL9s8J11wjsWf1NxFzWnbp). Its tables are built by `scale/figures.py` and `scale/report.py`.

## Purpose

The project corrects ERA5 runoff depth before it is routed, so that river-route's discharge matches gauges better.

- **Inputs:** ERA5 runoff is the only physical input, together with the time of year.
- **Routing:** river-route's routing is unchanged.
- **Production:** the correction is applied per grid cell, on the CPU with PyTorch, ahead of river-route.

## Data

- **Runoff.** Hourly ERA5 `ro` from `river-forecast-system-v3/forcings/era5/<year>.zarr`. It is summed to daily depth for every 0.25° cell in the global grid weights: 187,575 cells over 1950–2024. The extracted array is `work/global/era5_daily.npy`.
- **Network and weights.** The v3 global network (4.9M rivers, in DFS order) and `gridweights_ERA5`.
- **Gauges.** The 2026-10-21 DuckDB rebuild, `river-gauges-2026-10-21.duckdb`. A gauge is kept when it meets all of these:
  - it is assigned to a river;
  - it is not a duplicate;
  - it is not from CARAVAN;
  - its river's upstream area in the weights is within 50% of the provider's area.

  That leaves 37,661 scored gauges and 36,164 fitted gauges, in 3,785 basins. A basin here is the outermost watershed of a fitted gauge.
- **Unusable records.** In addition, a gauge is not fitted when its training record is flat or its mean flow is impossible for its drainage area. Flat records are fill values, such as 100,000 m³/s every day; impossible means more than 1 m³/s per km². Such a gauge is still scored.
- **Held-out data.** The 5-year blocks 1956–60, 1971–75, 1986–90, 2001–05 and 2016–20 are held out. Every other year from 1951 onward trains the model, and 1950 spins the channels up. The production model is the exception: it trains on every year (`--train-all`).

## Model

- **Areas.** Each basin is cut into incremental areas. An area is made of the cells that send most of their volume to a fitted gauge and to no fitted gauge upstream of it. An area smaller than half a median cell is merged into the area downstream of it. Every area has its own small MLP, applied to each of its cells.
- **Inputs.** The MLP sees, for each cell and day:
  - log1p of the cell's daily depth divided by its mean training depth μ, at lags of 0 to 7 days;
  - the trailing means over 14, 30 and 90 days, on the same scale;
  - the sine and cosine of the day of year, and a one-hot month.

  That is 25 inputs.
- **Network.** One tanh hidden layer of 16 units and two outputs, m and b. The corrected depth is

  d′ = d · exp(m) + μ · softplus(b)

  which is a multiplier on ERA5 plus a non-negative baseflow term. Optionally the multiplier is bounded to between 1/B and B (`--bound`), and the baseflow term is capped at c·μ (`--base-cap`). The model starts as no correction.
- **Simpler forms tried.** Seasonal scaling (T03) and a non-negative 60-day lag filter (T04).

## Routing inside the loss

River-route's static Muskingum routing is linear and time-invariant. So the daily mean discharge at a gauge is the sum, over cells, of each cell's daily depth convolved with that cell's impulse response at the gauge.

- **Responses.** Each response is computed by river-route's own numba kernel at the hourly step, with the trial's k and x, sub-reaches and subcycles. A one-day pulse is routed through the cell's rivers and everything downstream of them, and the result is averaged to daily means. The responses are cached in `work/responses/<routing>/`.
- **Training.** Routing is an FFT convolution in float32, with exact gradients.
- **Accuracy.**
  - Against river-route's hourly routing of real hourly runoff, the convolution has a median daily error of 2.5–4.6%, and captures the volume exactly.
  - The error is larger, 15–38%, in catchments under 500 km², where the timing within a day matters.
  - `scale/validate_rr.py` measures this on the trial results themselves.

## Loss and fitting

- **Loss per gauge.** Over its observed training days: |ME| / mean + RMSE / mean + w_KGE · (1 − KGE). Optional terms are w_NSE · (1 − NSE), an output penalty toward ERA5, and a hinge on any loss worse than ERA5's. Each area's loss is the mean over its gauges.
- **First pass.** Areas are fitted from upstream to downstream. While an area trains, the discharge its gauges receive from outside it is held at the current depths.
- **Second pass.** Each area is refitted against every fitted gauge its cells reach. Optionally this is limited to its own gauges and the nearest 3 downstream (`--reach-limit`). An optional guard keeps a refit only if the area's own gauges lose at most 5%.
- **Batched training** (`scale/batched.py`, the default from T23 on).
  - Areas are grouped into levels, where an area's level is one more than the deepest level upstream of it. All the areas of a level train together.
  - Each area stops when its loss stops improving (patience 20 steps), and keeps its best parameters.
  - Groups of up to 100 cells train on the CPU and larger groups on the Apple GPU (MPS). Inputs are chunked by cell so that no single tensor passes MPS's 2³¹-element limit.
  - A full global trial takes about 1.5 hours, against about 18 hours for the first sequential version.
- **Routing parameter sets.**
  - v3 published.
  - Phase-4 regional P13 refit, called "calibrated".
  - The refit repeated on corrected runoff, called "alternated".

## Measuring results

- **Scores.** KGE (2012), r, β, γ, NSE, and ME and RMSE over the mean, on the pooled held-out days of each gauge.
- **Gauges counted.** Only gauges with at least 365 held-out days are scored. Trials are compared over the gauges that every compared trial scored.
- **Failure tail.** Medians hide failures, so the report also tracks:
  - the share of gauges worse by more than 0.1 KGE;
  - runoff collapse, meaning β falling from above 0.6 to below 0.3;
  - blow-up, meaning β rising from below 1.5 to above 3.

## Results so far

| | held-out median KGE | NSE | gauges improved |
|---|---|---|---|
| ERA5 | about 0.24 | about 0.06 | – |
| T01: MLP, first pass, v3 routing | about 0.46 | about 0.20 | about 78% |
| T11: second pass + calibrated routing (best) | about 0.49 | about 0.27 | about 83% |

Medians are over the common gauges of the complete trials, giant basins included. What the trials show:

- **The KGE term** keeps the hydrograph realistic. Without it (T02), γ falls to about 0.72, and NSE rises while KGE falls.
- **Routing calibration** adds about 0.004 KGE, and alternating routing and correction adds nothing.
- **The second pass** adds about 0.02–0.03 KGE and cuts the share of gauges made worse. It doubles collapse, mostly at regulated gauges.
- **Gauges made worse** (about 10%) are, in order of share:
  - gauges where ERA5 was already good;
  - intermittent rivers;
  - small catchments;
  - regulated rivers, which carry most of the collapse.
- **Steady, regulated flows.** Where observed flow is much steadier than ERA5's, the correction learns the smoothing itself. That improves the scores, but the smoothing belongs in reservoir routing.

## Known limitations

- **Ungauged cells.** 39% of routed land drains to no fitted gauge, and stays uncorrected.
- **No time drift in the model.** The correction cannot change over time, but ERA5's bias does: β runs about 1.06 before 1980 and about 1.01 after.
- **Over-amplified storms.** The multiplicative form can over-amplify single storms.
- **No dam data.** There is no dam or reservoir dataset yet, so regulation is only proxied: by lakes on the network, by station names, and by the hydrograph's steadiness.
- **Missing basins in older trials.** Trials finished before the flat-record fix are missing the Paraná and Paraíba do Sul gauges.

## Production

Each step works on the CPU only.

1. `python -m scale.production --trial <trial>` writes `runoff_correction.pt`: a batched table of about 16,500 area models of 450 parameters each, plus a cell-to-area index and μ. It is about 33 MB.
2. `python -m scale.apply_production --model <pt> --out <dir> --first <year> --last <year>` writes corrected hourly zarr in ERA5's layout. A year of the globe takes about 40 s on one core. Each day keeps its hourly shape and its corrected daily volume.
3. River-route reads the corrected stores unchanged. It must use the routing parameters the correction was trained with.

## Code map

| File | Role |
|---|---|
| `scale/prepare.py` | global inputs: weights, gauges from DuckDB, observations, ERA5 daily, basins |
| `scale/basin.py` | basin inputs, impulse responses, area planning, the sequential trainer, scoring |
| `scale/batched.py` | the batched, early-stopping trainer and the regularization options |
| `scale/run_trial.py` | one trial over every basin: worker pools, resume, merge, done marker |
| `scale/production.py`, `scale/apply_production.py` | production export and application |
| `scale/validate_rr.py` | end-to-end validation in river-route |
| `scale/worse_gauges.py` | characterizing the gauges a trial makes worse |
| `scale/summarize.py`, `scale/figures.py`, `scale/report.py` | summary, figures, report |
| `correction.py` | numpy inference, used for checks |
| `OVERNIGHT.md` | the running log of trials and decisions |

## Reproducing a trial

```
.venv/bin/python -m scale.prepare --jobs 14
.venv/bin/python -m scale.run_trial --trial T24_cal-mlp-kge-2pass-reach3 --jobs 14 --giant-jobs 8 --order smallest \
    --routing regional-P13 --model mlp --kge-weight 1 --second-pass --reach-limit 3
.venv/bin/python -m scale.summarize && .venv/bin/python -m scale.figures && .venv/bin/python -m scale.report
```

Machine limits: use at most 14 CPU cores in total. Training defaults to the GPU (`--device auto`).

# Runoff bias correction with a routed-flow loss: design notes

Status: draft for refinement (2026-10-21). See PROMPT.md for the original request.

## Proposed method (as requested)

- Input: ERA5 runoff depth `ro` per 0.25° grid cell (the only feature for now).
- Features: lags of runoff, time-of-year encodings (month and day-of-year one-hots), and so on.
- Model: a PyTorch model outputs a bias-corrected depth for each cell and time step.
- Loss: includes the mean error (ME) and RMSE of discharge at gauges, after routing the corrected depth through the network over the training period.
- Fitting order: incrementally over a watershed, from upstream to downstream. Each step fits only the cells that drain to a gauge and are not already fitted.
- Inference: CPU only, very simple, and able to run on ERA5 from any period.

### Scope clarification (from the user)

The deliverable is **only the runoff correction step**: ERA5 depth → corrected depth. In production, routing stays in river-route, unchanged.

Any routing in torch exists **for training only**, to compute the routed-flow loss, and does not ship.

The production pipeline becomes:

    ERA5 ro → apply_correction (numpy, CPU) → river-route (unchanged) → Q

## What earlier phases tell us (../calibration*)

- Phase 1: routing calibration fixed timing (lag 1.14 → 0.86 d) but did not improve KGE.
  - Volume (β) and most of the correlation error come from runoff.
  - ERA5 is about 16% low on small basins and too flashy on large rivers. This project targets exactly that.
- Phase 2: letting x float drove it to 0, because x was absorbing runoff error. **The reverse risk applies here:** a runoff correction can absorb routing error. So we keep the routing fixed (P13 or v3 k, x = 0.2) and treat the correction as conditional on that routing.
- Phase 3: ERA5-Land alone raised median KGE from 0.22 to 0.28 on the Mississippi. That is a useful benchmark: a correction to ERA5 should at least match a switch of product.
- Data already available:
  - ERA5 zarr for 1940–2024.
  - Global network and grid weights.
  - Phase-4 gauges for 2000–2009 (20k gauges, daily, wide parquet).
  - Per-basin inputs and the `subset_network_to_river` helper.

## Key technical insight: the routing is linear, so the loss is cheap and exactly differentiable

River-route uses static Muskingum. For fixed k and x, discharge at a gauge g is a linear, time-invariant function of the lateral runoff volumes:

    Q_g(t) = Σ_c Σ_τ H_{c,g}(τ) · d_c(t − τ)

- d_c is the runoff depth in cell c.
- H_{c,g} is the impulse response from cell c to gauge g, in m³/s per m of depth. It already includes the area weights.

H can be computed once per basin and kept fixed:

1. Route a unit impulse through each river's own reach using river-route's exact coefficients. This handles sub-reaches and subcycles at the daily step.
2. Compose the reach responses downstream to each gauge by convolution (H_r = h_r ∗ H_next(r)). The kernel is truncated at L days (≈ 60–120 d, more for large basins).
3. Collapse rivers to cells: H_{c,g} = Σ_r w_{r,c} · H_r.

The routed flow then becomes a batched FFT convolution in torch. This gives:

- exact gradients, without porting the sequential Muskingum loop to torch;
- an evaluation that costs milliseconds rather than a routing run;
- the full multi-year period in every loss evaluation, not just a short window.

Both options below are training-only. Neither ships.

- **(a) Port the Muskingum recurrence to torch.** Loop over time, processing topological levels at each step. This is a direct, readable port, but there is a Python loop of (days × levels) per loss evaluation.
- **(b) Use the precomputed impulse-response kernels above.** This is the same linear math, but vectorised.

Recommendation: build (a) first. It is a small, clearly correct port, and we validate it against river-route. Then derive the kernels for (b) from (a) by routing impulses. That gives fast training, and keeps (a) as a reference to check (b) against.

Training will therefore be fast, not slow. We validate H once against a full river-route run; the difference should be truncation error only, so that check is required. One caveat: the routing runs at a daily step here, while production uses hourly runoff. That gap needs checking too, and it is small for daily gauge comparisons.

## Pros of the approach

1. **It trains on what we can observe.** There is no "true runoff" to fit. A loss on routed discharge at gauges is the only defensible target, and it directly optimises the β and r errors seen in phases 1 and 3.
2. **Inference is trivially cheap.** The fitted model works on runoff alone, so production applies it to the gridded `ro` before routing. Nothing else changes in the river-route pipeline. A per-cell linear filter is a dot product and runs on CPU with numpy; no torch is needed in production.
3. **Lags let the model fix flashiness, not only volume.** A non-negative filter over past runoff behaves like a learned storage or baseflow reservoir. That addresses "too flashy on large rivers" in a way a scaling factor cannot.
4. **Fitting upstream to downstream keeps each step small and well posed.** Headwater gauges pin their own cells. Downstream gauges see only their incremental area, plus fixed corrected inflow from upstream. This mirrors the phase-3 stretch-by-stretch procedure, which worked.
5. **Seasonal encodings capture seasonal bias.** Examples are snowmelt timing and frozen-ground runoff, where ERA5 has known seasonal errors.

## Cons and risks (with mitigations)

1. **Equifinality: the problem is badly underdetermined.** A gauge sees one aggregated series. Many cell-level corrections produce the same hydrograph. Inside one incremental area, cells cannot be told apart.
   → Share parameters within each incremental area: one model per area, not per cell. Regularise toward the identity (no correction). Penalise departures in total volume. Allow per-cell freedom only through cell-level runoff statistics.
2. **Day-of-year one-hot (366 columns) will overfit.** It is also discontinuous and awkward in leap years, and gives about 366 × n parameters fitted on 10 years of data per area.
   → Use 2–3 sin/cos harmonics of day of year, or month one-hots (12). Keep DOY one-hot only as an ablation.
3. **Ungauged cells, which are most of the globe, get no model.** A per-area model applies only where a gauge sits downstream.
   → For the prototype, accept that limitation and leave such cells uncorrected. For production we will need a transfer rule: nearest neighbour, clusters in runoff-climatology space, or later a global shared model with cell attributes. **This is the biggest design decision for later and should shape the model form now.** A shared model with runoff-derived descriptors (mean, CV and seasonality of the cell's own ERA5 runoff) still counts as "runoff-only" and transfers.
4. **The correction can absorb routing and gauge problems.** Reservoir regulation, diversions and bad gauge pairings will be learned as "runoff bias". Routing timing error will be learned as lag weights.
   → Exclude regulated gauges, or flag them and down-weight their loss. Keep the routing fixed. Check that the lag filters stay physically plausible, for example a non-negative filter whose mass sits mostly at short lags.
5. **Fitting step by step accumulates and freezes error.** An upstream mistake is frozen, and downstream areas compensate for it. Grid cells straddle area boundaries; at 0.25° a cell often drains to two areas.
   → Assign each cell to the area that holds its largest weight share. Because the loss is cheap (see the linear-routing insight), finish with a joint fine-tune of all areas against all gauges at low learning rate.
6. **ME and RMSE are scale-dependent and peak-dominated.** RMSE weights large rivers and floods. ME alone can trade over- and under-prediction against each other.
   → Normalise each gauge's ME and RMSE by its observed mean. Optionally add a KGE term (r, β, γ). Mask NaN days in the observations. Allow a spin-up window equal to the kernel length L.
7. **"Any time period" assumes the bias is stationary.** ERA5's assimilated observing system changes, and is especially sparse before 1979. Land use and climate change too.
   → Train on one decade and validate on another (phase-4 gauge_years supports this). Report skill by decade.
8. **Time resolution.** Gauges are daily, but ERA5 and production routing are hourly.
   → Fit at daily resolution. At inference, compute the daily correction and apply it to the hourly values as the ratio d'_day / d_day, spread uniformly within the day. This preserves daily mass exactly. A pure FIR filter could also run hourly with resampled weights.
9. **Mass creation.** An additive or unconstrained output can create water, and negative depths are possible.
   → Make the output non-negative by construction (softplus, or a non-negative filter). Report the change in long-term volume per area.

## Refined model proposal (tiers, simplest first)

All tiers run at daily resolution. Each incremental area a has its own parameters, shared by its cells.

- **T0, seasonal scaling:** d' = d · exp(s_a(doy)), where s_a uses 2–3 harmonics. This is a volume and seasonality baseline with about 5 parameters per area.
- **T1, non-negative lag filter (recommended first ML model):**
  d'(t) = exp(s_a(doy)) · Σ_{τ=0..T} a_τ · d(t − τ), with a = softplus(θ) normalised to sum to 1 and T ≈ 30–60 d. Optionally add longer antecedent means (7, 30 and 90 d) as extra taps. Inference cost is one convolution per cell.
- **T2, small MLP** on [lags, harmonics, antecedent means] → multiplicative factor. Use only if T1 plateaus. Inference is still numpy matmuls, so CPU only.

## Prototype plan

1. Environment: create a local uv venv with Python 3.14, torch (CPU/MPS), and editable river-route plus xarray and zarr.
2. Pilot basin: pick a mid-size basin with nested gauges, on the order of 20–50 gauges.
3. Precompute:
   - the basin subset;
   - daily ERA5 runoff at the basin cells for 1999–2009;
   - H_{c,g} kernels.
   Validate H against river-route.
4. Fit T0, then T1, area by area from upstream to downstream (2000–2005). Validate on 2006–2009 and on a different decade.
5. Report KGE, β, r, γ, ME and RMSE before and after at every gauge. Use the ERA5-Land result as a benchmark where it is available.
6. Export the per-area parameters to a small parquet or npz, plus a numpy-only `apply_correction(ro, ...)` function.

## Evaluation of the final model (decided 2026-10-24)

The final forms of the model need a comprehensive evaluation with **both** kinds of holdout, not one or the other:

1. **Held-out years** (what every trial uses now): the 5-year blocks 1956–60, 1971–75, 1986–90, 2001–05 and 2016–20 stay out of training. This measures skill in unseen years at gauged places.
2. **Held-out gauges**: a fixed sample of gauges is never used in training, so the correction is scored at places it never saw. This measures skill at unseen locations, which is what an ungauged river gets.

Report both, separately and crossed (unseen gauges in unseen years), with the usual tail-first measures. Break them down by drainage area, by provider/region, and by how much of a catchment lies in corrected cells.

**Why:** the river-route validation of T34 on the 2026-10-23 gauge database showed the gap between the two. At 4,675 new gauges T34 never saw, the median KGE gain was +0.095 (0.146 → 0.241), against +0.225 at its training gauges, and 25% of them got worse by more than 0.1, against 10%. Under 100 km² the gain was close to zero. The page is https://claude.ai/artifact/4Gynzgm78YB3m58UncchpS.

**When:** trials until then train on all gauges. T36 restarted on all gauges of the 2026-10-23 database. Choose the held-out gauge sample once the design is settled, and stratify it by area and region so the small catchments and sparse regions are represented. Keep it the same across the final comparisons. The production model is trained on everything afterwards.

## Roadmap (set by the user, 2026-10-24)

1. **This project: finish the best ERA5 runoff-only model on the 0.25° grid.** Settle the design, then evaluate on held-out years and held-out gauges (see above), then train the production model on everything.
2. **A new project: forecasts.** Start with ECMWF IFS ensemble forecasts (50 + 1 members) on the 0.25° ERA5 grid. Unrestricted reforecasts are available for training. Increasing resolution was planned for that project; on 2026-10-24 the user moved the quarter-cell test into this one (see "Downscaling" below). Notes carried over from the discussion:
   - Keep one climatology for forecasts and the retrospective run. Forecasts start from the corrected-ERA5 state.
   - Map IFS runoff to **raw** ERA5 per cell, lead day and season window (quantile mapping first). Then apply the same gauge-trained correction model as the retrospective run. Mapping straight to corrected ERA5 would lose the model's dependence on antecedent conditions (lags, 14/30/90-day means).
   - Ensemble: all members share the mapping and the model. The mapping is learned on the pooled 11 reforecast members and applied to each of the 51. It is monotone per cell and step, so members keep their order and coherence. Spread reliability is checked against gauges (CRPS, spread–error, rank histograms by lead), and a discharge-level spread correction is added only if needed.
   - Get 0.25° IFS from MARS with `interpolation=grid-box-average` (conservative), not bilinear, or regrid the native O1280 files conservatively. Difference the accumulations to steps, then daily totals. The operational files are O1280 runoff (param 205), hourly to 90 h, 3-hourly, then 6-hourly.
   - Quarter cells: the parent cell's correction × exp(δ_q). Each δ_q is a static per-quarter offset, the δ_q sum to zero area-weighted within the parent, and an L2 penalty holds them at 0 unless gauges split the cell. This keeps equifinality from growing 4×. It needs a river-route weight table at 0.125°.
3. **A possible third phase: more hydromet variables as inputs, and more complex architectures.**

## Downscaling: ERA5 quarter cells against ERA5-Land (2026-10-24)

On 2026-10-24 the user asked to test quarter cells in this project, before the forecast project. The test runs on small basins first; the Mississippi waits until the method and its cost are understood. If quarters prove out, the forecast project inherits them, and the IFS mapping is then done on quarter cells.

### Quarter cells, as implemented

- Each 0.25° ERA5 cell is cut into four 0.125° cells. Quarter (qx, qy) has its center at longitude 0.125 qx − 0.0625 and latitude 90.0625 − 0.125 qy, and its parent is (qx // 2, qy // 2).
- Weights: `scale/quarter_weights.py` runs in river-route's environment. It intersects the quarters with the RFS catchment polygons (`hydrography/region=*/catchments_*.geo.parquet`). On the 150 test basins the four quarters reproduce ERA5's weight of every river and cell exactly (ratio 1.0000 on 165,515 weights). The 6,090 parent cells become 18,820 quarter cells.
- Model: a quarter takes its parent's ERA5 depth and its parent's MLP correction, times exp(δ_q). δ_q is one static number per quarter. Within each parent the δ_q are centered so that the parent's water in the basin is unchanged; the weights are each quarter's area inside the basin. A penalty, `--quarter-penalty`, holds δ toward 0. Areas own whole parent cells, so all four quarters share one MLP. Offsets move only where gauges split a cell; elsewhere the quarters equal their parent. This keeps equifinality from growing 4×.
- Check: `--quarter-fixed` (δ = 0) reproduces the 0.25° result. Cost on the first small basins: about 2.2× the time for 3× the cells, with modest memory growth.
- Test: `scale/queue_quarter.sh` runs 150 small basins (75 with side-by-side gauge conflicts, 75 random): the 0.25° baseline, quarters with fixed δ, and quarters with δ free at penalty 0.1. `scale/quarter_compare.py` compares scores and cost.

### ERA5-Land as the alternative

**ERA5-Land, pros:** real finer-scale information at 0.1°, with an elevation-adjusted temperature and an updated land model. Snow, mountains and soils vary inside an ERA5 cell, in every cell, gauged or not. Its runoff is often better as it comes: in phase 3 the Mississippi's median KGE went from 0.22 to 0.28. The sub-cell detail isn't learned, so it adds no equifinality. Its grid is close to the IFS O1280 forecast grid.

**ERA5-Land, cons:**
- Precipitation is ERA5's 0.25° rain interpolated, so storms inside a cell are still smeared. The added detail comes from elevation, temperature and soils, not rain.
- It still needs a correction. A correction per 0.1° cell multiplies equifinality about 6× unless the cells are tied to 0.25° parents, which is the same problem as quarters.
- It means starting over: a new weight table, new responses, retraining every trial, and about 6× the cells.
- Its land-only mask leaves gaps at coasts and lakes.
- It breaks the single-product chain: the retrospective run, the forecast starting state and the IFS mapping would all move to it. Its release has historically lagged ERA5's near-real-time version, so check the current lag before relying on it.

**Quarters, pros:** cheap, and in place: the same data and pipeline, and one climatology for the retrospective run and the forecasts. Freedom appears only where gauges can identify it, and it targets the measured problem directly: gauges sharing a cell but needing different corrections.

**Quarters, cons:**
- No new physical information. Ungauged quarters get only their parent.
- The offsets are static, one per quarter for all weather, so storms inside a cell are still not resolved.
- They can fit gauge errors (side channels, abstractions) as real sub-cell differences. The penalty controls this, and its strength is the main setting to tune.
- They are still coarser than ERA5-Land.

### A hybrid for later (phase 3)

Use ERA5-Land's long-term pattern inside each ERA5 cell as the prior of the quarter offsets. For example, take δ_q's prior as the log of the quarter's ERA5-Land mean runoff over its parent's, and penalize departures from that prior instead of from 0. Ungauged quarters then get physically based detail, gauges still adjust it, and ERA5 stays the single time series. Try this only after plain quarters show a gain.

### Memory after the crash of 2026-10-24

T37's first run (7 giant + 15 small workers) ran the machine out of memory at 06:10 UTC: workers held 28–50 GB each, and about 300 GB of GPU memory was wired by Metal. Six changes followed:

1. Quarters run the MLP once per parent cell.
2. The routing FFT runs once per parent cell; each quarter's spectrum is scaled by its offset.
3. The time-of-year inputs are shared through the first layer.
4. The GPU cache is released after each basin, and each worker's GPU memory is capped (`--mps-limit 0.15` of Metal's working set, about 75 GB).
5. The group limits are back to 20,000 pairs, 1,500 cells and 2,000 gauges.
6. Three giant workers.

Changes 1–3 reproduce results to rounding. On the 150 test basins they cut summed time by 24%, peak worker memory by 37% (7.8 → 4.9 GB) and GPU memory by 14%. `scale/memlog.sh` keeps a passive record of memory every minute in logs/memory.log.

### Overnight plan (2026-10-24)

1. T37: quarters with penalty 0.1 on every basin, compared with T36 (0.25°, same settings).

### Producing a quarter-cell model (T37)

Quarters of a cell share the cell's ERA5 runoff and MLP correction and differ only by exp(δ). So production stays on the 0.25° grid with two files in work/trials/T37_quarters-p01_rr/:

- `runoff_correction.pt`: one MLP per ERA5 cell (121,773 cells, 19,310 areas, 36 MB), applied by scale.apply_production as before.
- `gridweights_ERA5_quarters.nc`: river-route's global weight table with each weight's proportion scaled by its quarters' area-weighted exp(δ). The areas are unchanged. 4.6 of 7.7 million weights are scaled, 0.52–1.54 at the 1st–99th percentiles.

They are built by scale/quarter_export.py and scale/quarter_gridweights.py. River-route needs no change. Not yet checked through river-route; scale.validate_rr --trial T37_quarters-p01_rr does that, about 20 minutes.

## The one-pass design and what is still open (2026-10-25)

The current design (T56, T50 on the test basins) fits each basin once, from upstream to downstream. There is no second
pass. ERA5 cells are split at area boundaries and every fitted gauge keeps its own area (no merging). Corrected runoff
is never below zero. The user's aim is to predict natural flows: where a river loses water, overpredicting is better
than drying the river or making it negative. Gauges on losing rivers are marked, not modelled:
work/losses/marked_losing.parquet holds the 2,491 gauges whose observed flow is less than what the fitted gauges
above them deliver (scale/losses.py).

What was tried and set aside:
- **A learned reach loss as negative runoff (T47–T49).** It gave the best scores but negative discharge at hundreds
  of gauges in the check basins and an estimated few thousand worldwide. Timing the removal by deconvolution only
  halved it, and clipping at zero is not a fix.
- **Five ways of treating marked gauges (T51–T55):** not fitted, observed flow as a lower bound, timing and
  variability only, loss at a tenth, and borrowing an upstream area's model. None beat fitting them normally (T50).

### Open issues, to be addressed later

1. **Modelling losing reaches: a future phase, in river-route (decided by the user, 2026-10-25).** Rivers lose water
   between gauges (abstraction, irrigation, seepage, evaporation), and runoff alone cannot represent it. T56 is taken
   as the best option for now: it gives valid flows but a heavier tail than T49 (on 25,329 shared held-out gauges,
   715 below KGE −1 against T49's 510; 556 against 451 at gauges not marked as losing). A future phase adds a
   **losing-river mechanism to river-route itself**: a loss applied in routing, to the water passing through a reach,
   so that the flow can never go below zero, with the loss trained alongside the runoff correction. This should
   restore T49's gains without its negative flows. Still to choose: the form of the loss (a constant fraction as in
   T49, seasonal, or capacity-limited) and how many parameters the gauges can support. The starting points are the
   marked gauges (work/losses/marked_losing.parquet), the gauge-only water balance (scale/losses.py) and T49's
   learned losses.
2. **Forecasts.** The second project in the roadmap above: ECMWF IFS ensemble forecasts corrected with the same model,
   once the retrospective design is settled.

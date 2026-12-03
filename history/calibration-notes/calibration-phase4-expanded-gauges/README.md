# Calibration phase 4: the rebuilt gauge database

The prompts and what was built are in `PROMPT.txt`.

| Folder | What it holds |
|---|---|
| `inputs/2000-2009_rebuilt-gauges/` | Every assigned gauge of the rebuilt database with >= 365 days in 2000-2009 (`gauges/`), and `16-groups/group-NN/` the network, grid weights, and gauges of each group of independent watersheds |
| `inputs/2000-2009_rebuilt-gauges_no-caravan/` | The same without CARAVAN gauges (current default) |
| `validation/2000-2009_era5_v3-published[_no-caravan]/` | v3 network as published, ERA5, spin up 1999, scored 2000-2009: `metrics.parquet`, `monthly.parquet`, `simulated.parquet`, `summary.txt` |
| `figures/<validation run>/` | Histograms and CDFs of every metric and of the monthly KGE and NSE |
| `analysis-scripts/` | `metric_histograms.py <run>` draws the figures (needs matplotlib: `~/code/hydrography/.venv/bin/python`) |
| `logs/` | The log of each run |

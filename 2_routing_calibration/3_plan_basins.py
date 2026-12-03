"""
Plan the stretch calibration of 4_stretches.py: each basin, a terminal watershed named by its outlet river, gets the
--years-year period from --first-start to --last-year in which it has the most gauges with at least --min-days observed
days, and the gauges of that period, the network upstream of them, and its grid weights are written to
<root>/<outlet>_<first>-<last>/, the folder 4_stretches.py takes as --inputs. The choices are written to
<root>/basins.json, which run_stretches.sh reads.

Every terminal watershed with a gauge is planned, or only the outlets given by --basin. A basin already prepared is
skipped, so a rerun prepares only what is missing. The year counts of every gauge come from the --inputs of
1_regional_equations.py (gauge_years.parquet, gauge_locations.parquet), so it must have run first.

This is prepare_basins.py of calibration phase 4, which planned five named basins; it now plans every gauged one.

    python 2_routing_calibration/3_plan_basins.py --hydrography $HYDROGRAPHY --routing $ROUTING --gauges $GAUGE_DB \\
        --exclude-providers CARAVAN --counts <the --inputs of 1_regional_equations.py> \\
        --root $CALIBRATION/routing/basins-inputs_20yr
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from rfs_calibration.routing.common import read_period_gauges, reference_network, write_group


def main(args: argparse.Namespace) -> None:
    args.root.mkdir(parents=True, exist_ok=True)
    plan_file = args.root / 'basins.json'
    plan = json.loads(plan_file.read_text()) if plan_file.exists() else {}
    network = pd.read_parquet(reference_network(args.routing), columns=['riverId', 'nextRiverId', 'upstreamCount'])
    river_ids, upstream = network['riverId'].to_numpy(), network['upstreamCount'].to_numpy()
    locations = pd.read_parquet(args.counts / 'gauge_locations.parquet')
    years = pd.read_parquet(args.counts / 'gauge_years.parquet')
    first, last = args.first_start, args.last_year + 1
    days = years[(years['year'] >= first) & (years['year'] < last)]
    days = days.pivot_table(index='gid', columns='year', values='days', fill_value=0)
    days = days.reindex(index=locations['gid'], columns=range(first, last), fill_value=0).to_numpy()
    cumulative = np.concatenate((np.zeros((days.shape[0], 1)), days.cumsum(axis=1)), axis=1)
    gauge_rows = pd.Index(river_ids).get_indexer(locations['riverId'])

    if args.basin:
        outlets = [int(outlet) for outlet in args.basin]
    else:  # every outlet whose watershed, the upstreamCount rows before it, holds a gauge
        outlet_rows = np.flatnonzero(network['nextRiverId'].to_numpy() == -1)
        first_rows = outlet_rows - upstream[outlet_rows]
        gauged = np.searchsorted(np.sort(gauge_rows[gauge_rows >= 0]), first_rows, side='left')
        ends = np.searchsorted(np.sort(gauge_rows[gauge_rows >= 0]), outlet_rows, side='right')
        outlets = river_ids[outlet_rows[ends > gauged]].tolist()
    print(f'{len(outlets)} basins to plan, {len(plan)} already planned', flush=True)

    L = args.years
    for outlet in outlets:
        name = str(outlet)
        if name in plan and (Path(plan[name]['inputs']) / 'network.parquet').exists():
            continue
        row = int(np.flatnonzero(river_ids == outlet)[0])
        inside = np.flatnonzero((gauge_rows >= row - upstream[row]) & (gauge_rows <= row))
        counts = {
            s: int(((cumulative[inside, s - first + L] - cumulative[inside, s - first]) >= args.min_days).sum())
            for s in range(first, last - L + 1)
        }
        start = max(counts, key=lambda s: (counts[s], s))
        if counts[start] == 0:
            print(f'{name}: no gauge has {args.min_days} days in any {L}-year period, skipped', flush=True)
            continue
        directory = args.root / f'{name}_{start}-{start + L - 1}'
        directory.mkdir(parents=True, exist_ok=True)
        period = argparse.Namespace(
            gauges=args.gauges,
            score_start=f'{start}-01-01',
            end=f'{start + L}-01-01',
            min_days=args.min_days,
            jobs=args.jobs,
            exclude_providers=args.exclude_providers,
        )
        if not (directory / 'gauges' / 'observed.parquet').exists():
            read_period_gauges(period, river_ids[row - upstream[row] : row + 1]).to_parquet(directory / 'gauges')
        gauges = pd.read_parquet(directory / 'gauges' / 'locations.parquet')
        if not (directory / 'network.parquet').exists():
            write_group(args.routing, directory, gauges['riverId'].to_numpy())
        rivers = pd.read_parquet(directory / 'network.parquet', columns=['riverId']).shape[0]
        plan[name] = {
            'outlet': outlet,
            'inputs': str(directory),
            'start': f'{start - 1}-01-01',
            'score_start': f'{start}-01-01',
            'end': f'{start + L}-01-01',
            'gauges': int(gauges.shape[0]),
            'rivers': int(rivers),
            'gauges_ever': int(inside.shape[0]),
        }
        partial = plan_file.with_suffix('.partial.json')
        partial.write_text(json.dumps(plan, indent=2))
        os.replace(partial, plan_file)
        print(f'{name}: {start}-{start + L - 1}, {gauges.shape[0]} of {inside.shape[0]} gauges, {rivers} rivers',
              flush=True)
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hydrography', type=Path, required=True, help='the published v3 hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True,
                        help='the routing folder of 1_inputs/: the reference network and the ERA5 grid weights')
    parser.add_argument('--gauges', type=Path, required=True, help='gauge database')
    parser.add_argument('--counts', type=Path, required=True,
                        help='the --inputs of 1_regional_equations.py, with gauge_years.parquet and gauge_locations.parquet')
    parser.add_argument('--root', type=Path, required=True, help='folder of the basins\' inputs and basins.json')
    parser.add_argument('--basin', nargs='+', help='plan only these outlet riverIds')
    parser.add_argument('--exclude-providers', nargs='*', default=[], help='skip providers whose name contains these')
    parser.add_argument('--years', type=int, default=20, help='years of each basin\'s period')
    parser.add_argument('--first-start', type=int, default=1942, help='earliest first year (ERA5 1940 spins up)')
    parser.add_argument('--last-year', type=int, default=2024)
    parser.add_argument('--min-days', type=int, default=365, help='fewest observed days of a gauge in the period')
    parser.add_argument('--jobs', type=int, default=16, help='processes reading the gauges')
    args = parser.parse_args()
    for name in ('hydrography', 'routing', 'gauges', 'counts', 'root'):
        setattr(args, name, getattr(args, name).expanduser())
    main(args)

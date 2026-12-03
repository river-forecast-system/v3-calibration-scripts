"""
Write the calibrated routing parameters, the routing every product routes with:

    routing/region=<id>/network.parquet    river-route's network file: riverId, nextRiverId, muskingumK, muskingumX,
                                           riverIndex, upstreamCount
    routing/global/network.parquet         every region's, in riverIndex order, to route the whole world at once

A river takes the k and x of the stretch calibration of its basin, 4_stretches.py's celerity.parquet in each run folder
under --stretches, and every other river keeps its baseline, routing_baseline.parquet of 2_baseline_routing.py: the
rivers upstream of no gauge, and the basins whose stretches are not fitted. Basins are separate watersheds, so no
river is in two runs, which is checked. The rows are those of routing_reference.parquet, and each table is checked by
building a river_route.Network from it.

--lakes names a table of riverId, muskingumK, muskingumX, the lake calibration's, whose rivers take its k and x over
the stretches' and the baseline's. --name writes the network under another name: pipeline.sh writes the first pass as
network_pass1.parquet, the network the runoff correction trains against, and only the second as network.parquet.

Only finished runs are read: a run is finished when it has celerity.parquet, which 4_stretches.py writes last. The
script says how many rivers each source gives. A region whose network.parquet exists is skipped, as is a global file
that exists; a file is only rebuilt once you delete it, so after more basins are fitted, delete the network.parquet of
their regions and the global one and run it again.

    python 2_routing_calibration/5_routing_parameters.py --hydrography $HYDROGRAPHY --routing $ROUTING \\
        --stretches $CALIBRATION/routing/stretches [--lakes <lakes.parquet>] [--name network_pass1.parquet]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import river_route as rr

from rfs_calibration.regions import list_regions, write_global, write_in_place

BASELINE_NETWORK = 'routing_baseline.parquet'
ROUTING_NETWORK = 'network.parquet'


def stretch_parameters(stretches: Path) -> pd.DataFrame:
    """The k and x of every river of every finished stretch run, indexed by riverId."""
    runs = sorted(stretches.glob('*/celerity.parquet'))
    tables = []
    for path in runs:
        table = pd.read_parquet(path, columns=['riverId', 'muskingumK', 'x'])
        tables.append(table.rename(columns={'x': 'muskingumX'}).assign(run=path.parent.name))
    if not tables:
        return pd.DataFrame(columns=['muskingumK', 'muskingumX', 'run'], index=pd.Index([], name='riverId'))
    table = pd.concat(tables, ignore_index=True)
    if table['riverId'].duplicated().any():
        twice = table.loc[table['riverId'].duplicated(keep=False)]
        raise ValueError(f'{twice["riverId"].nunique():,} rivers are in two stretch runs, e.g. in '
                         f'{sorted(twice["run"].unique())[:2]}')
    print(f'{len(runs)} finished stretch runs with {len(table):,} rivers', flush=True)
    return table.set_index('riverId')


def lake_parameters(path: Path | None) -> pd.DataFrame:
    """The k and x of the lake calibration, indexed by riverId, or no rows without --lakes."""
    if path is None:
        return pd.DataFrame(columns=['muskingumK', 'muskingumX'], index=pd.Index([], name='riverId'))
    table = pd.read_parquet(path, columns=['riverId', 'muskingumK', 'muskingumX'])
    if table['riverId'].duplicated().any():
        raise ValueError(f'{path}: a river is listed twice')
    print(f'{len(table):,} lake rivers from {path}', flush=True)
    return table.set_index('riverId')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hydrography', type=Path, required=True, help='the published hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True,
                        help='the routing folder, with the routing_baseline.parquet of 2_baseline_routing.py')
    parser.add_argument('--stretches', type=Path, required=True,
                        help='the folder of the runs of 4_stretches.py, one folder each')
    parser.add_argument('--lakes', type=Path, help='the lake calibration: riverId, muskingumK, muskingumX')
    parser.add_argument('--name', default=ROUTING_NETWORK, help=f'the file written, default {ROUTING_NETWORK}')
    args = parser.parse_args()
    for name in ('hydrography', 'routing', 'stretches', 'lakes'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())

    regions = list_regions(args.hydrography)
    if missing := [r for r in regions if not (args.routing / f'region={r}' / BASELINE_NETWORK).exists()]:
        raise SystemExit(f'{len(missing)} regions have no {BASELINE_NETWORK}, run 2_baseline_routing.py first')
    todo = [r for r in regions if not (args.routing / f'region={r}' / args.name).exists()]
    print(f'{len(regions) - len(todo)} of {len(regions)} regions already have {args.name}', flush=True)
    if todo:
        fitted = stretch_parameters(args.stretches)
        lakes = lake_parameters(args.lakes)
        for region in todo:
            table = pd.read_parquet(args.routing / f'region={region}' / BASELINE_NETWORK)
            k = fitted['muskingumK'].reindex(table['riverId']).to_numpy(dtype=np.float64)
            x = fitted['muskingumX'].reindex(table['riverId']).to_numpy(dtype=np.float64)
            calibrated = np.isfinite(k)
            table['muskingumK'] = np.where(calibrated, k, table['muskingumK'])
            table['muskingumX'] = np.where(calibrated, x, table['muskingumX'])
            lake_k = lakes['muskingumK'].reindex(table['riverId']).to_numpy(dtype=np.float64)
            lake_x = lakes['muskingumX'].reindex(table['riverId']).to_numpy(dtype=np.float64)
            lake = np.isfinite(lake_k)
            table['muskingumK'] = np.where(lake, lake_k, table['muskingumK'])
            table['muskingumX'] = np.where(lake, lake_x, table['muskingumX'])
            network = rr.Network(table)  # checks the network and its k and x
            write_in_place(args.routing / f'region={region}' / args.name, network.to_parquet)
            print(f'{region}: {network.size:>9,} rivers, {int((calibrated & ~lake).sum()):>9,} from stretches, '
                  f'{int(lake.sum()):>6,} from lakes, the rest baseline', flush=True)
    write_global(args.hydrography, args.routing, args.name)

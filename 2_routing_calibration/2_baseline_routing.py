"""
Write the baseline routing of every river: the k and x the regional equations of 1_regional_equations.py give it, the
routing of every river that 4_stretches.py does not calibrate further, which is every river upstream of no gauge.

    routing/region=<id>/routing_baseline.parquet    river-route's network file: riverId, nextRiverId, muskingumK,
                                                    muskingumX, riverIndex, upstreamCount
    routing/global/routing_baseline.parquet         every region's, in riverIndex order

A river's celerity is the equations' piecewise linear function of its drainage area (DSContArea), times the multiplier
of its region and size and, for a lake, the lake multiplier, held within the fit's bounds; its k is its Length over
that celerity, and its x the fit's fixed x. The rows are those of routing_reference.parquet, with its k and x replaced,
and each table is checked by building a river_route.Network from it.

The equations are evaluated once for the whole world, from the global reference network and every region's metadata.
A region whose file exists is skipped, as is a global file that exists; a file is only rebuilt once you delete it.

    python 2_routing_calibration/2_baseline_routing.py --hydrography $HYDROGRAPHY --routing $ROUTING \\
        --equations <the run of 1_regional_equations.py>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import river_route as rr

from rfs_calibration.regions import REFERENCE_NETWORK, list_regions, write_global, write_in_place
from rfs_calibration.routing.common import base_celerity, read_metadata, reference_network

BASELINE_NETWORK = 'routing_baseline.parquet'


def baseline_k(args: argparse.Namespace, network: rr.Network) -> tuple[np.ndarray, float]:
    """(rivers,) the k of every river of the network under the equations, and their x."""
    best = json.loads((args.equations / 'best.json').read_text())
    metadata, lakes = read_metadata(args.hydrography)
    fit = argparse.Namespace(base=args.equations, fixed_x=best['fixed_x'])
    celerity = base_celerity(fit, network, metadata, lakes, None)
    length = metadata.set_index('riverId')['Length'].reindex(network.river_ids).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(celerity) & (celerity > 0)) or not np.all(np.isfinite(length)):
        raise ValueError('the equations give a river no positive celerity, or a river has no Length')
    return length / celerity, float(best['fixed_x'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hydrography', type=Path, required=True, help='the published hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True, help='the routing folder of 1_inputs/')
    parser.add_argument('--equations', type=Path, required=True,
                        help='the run of 1_regional_equations.py, its folder with best.json')
    args = parser.parse_args()
    for name in ('hydrography', 'routing', 'equations'):
        setattr(args, name, getattr(args, name).expanduser())

    regions = list_regions(args.hydrography)
    todo = [r for r in regions if not (args.routing / f'region={r}' / BASELINE_NETWORK).exists()]
    print(f'{len(regions) - len(todo)} of {len(regions)} regions already have {BASELINE_NETWORK}', flush=True)
    if todo:
        reference = pd.read_parquet(reference_network(args.routing))
        k, x = baseline_k(args, rr.Network(reference_network(args.routing)))
        baseline = reference.assign(muskingumK=k, muskingumX=x)
        rows = pd.Index(baseline['riverId'])
        for region in todo:
            ids = pd.read_parquet(args.routing / f'region={region}' / REFERENCE_NETWORK, columns=['riverId'])['riverId']
            table = baseline.iloc[rows.get_indexer(ids)].reset_index(drop=True)
            network = rr.Network(table)  # checks the network and its k and x
            write_in_place(args.routing / f'region={region}' / BASELINE_NETWORK, network.to_parquet)
            print(f'{region}: {network.size:>9,} rivers, median k {np.median(table["muskingumK"]) / 3600:.2f} h',
                  flush=True)
    write_global(args.hydrography, args.routing, BASELINE_NETWORK)

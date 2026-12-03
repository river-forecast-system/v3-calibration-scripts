"""
Write the reference network of each region of the v3 hydrography into the routing folder, which mirrors the
hydrography's region=<id> partition and global/ and is published beside it as routing/:

    routing/region=<id>/routing_reference.parquet    river-route's network file: riverId, nextRiverId, muskingumK,
                                                     muskingumX, riverIndex, upstreamCount
    routing/global/routing_reference.parquet         every region's, in riverIndex order

Its k and x are the reference every calibration is compared with, and no product routes with them: every river's
celerity is 0.5 m/s, so k is its Length over 0.5 m/s, and x is 0.2. The hydrography carries no routing parameters.
Every other file of the routing folder follows this network row for row: the grid weights of 2_gridweights_regular.py
and 3_gridweights_reduced.py, the baseline of 2_routing_calibration/2_baseline_routing.py, and the calibrated
network.parquet of 2_routing_calibration/5_routing_parameters.py.

The table lists the region's rivers in riverIndex order. The hydrography numbers its rivers in depth-first post-order,
so the rivers upstream of a river are the upstreamCount rows before it, which is the order river-route requires of a
network, and riverIndex keeps the hydrography's global numbering. Nothing in the router matches a weight table to the
network by id: lateral inflow column i is routed into river i. Each table is checked by building a river_route.Network
from it, which refuses a network that is not closed, in DFS order, and counted by upstreamCount, or whose k or x is out
of range.

Regions are independent and run in parallel, biggest first. A region whose file exists is skipped, as is a global file
that exists; a file is only rebuilt once you delete it. The global file is written once every region has one. Each
file is written to a temporary name and renamed into place, so an interrupted run never leaves a file that looks
finished.

    python 1_inputs/1_reference_routing.py --hydrography $HYDROGRAPHY --routing $ROUTING
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import river_route as rr

from rfs_calibration.regions import REFERENCE_NETWORK, list_regions, prepare_all, write_global, write_in_place
from rfs_calibration.routing.common import REFERENCE_CELERITY, REFERENCE_X

METADATA_COLUMNS = ['riverId', 'nextRiverId', 'riverIndex', 'upstreamCount', 'Length']


def reference_table(metadata: pd.DataFrame, region: str) -> rr.Network:
    """The region's metadata as river-route's network with the reference k and x, checked to be one contiguous run of
    riverIndex and a closed network in DFS order with valid k and x."""
    metadata = metadata.sort_values('riverIndex', kind='stable')
    index = metadata['riverIndex'].to_numpy()
    if not np.array_equal(index, np.arange(index[0], index[0] + index.size)):
        raise ValueError(f'{region}: riverIndex is not one contiguous run')
    table = pd.DataFrame({
        'riverId': metadata['riverId'].to_numpy(),
        'nextRiverId': metadata['nextRiverId'].to_numpy(),
        'muskingumK': metadata['Length'].to_numpy(dtype=np.float64) / REFERENCE_CELERITY,
        'muskingumX': np.full(len(metadata), REFERENCE_X),
        'riverIndex': index,
        'upstreamCount': metadata['upstreamCount'].to_numpy(),
    })
    try:
        return rr.Network(table)
    except ValueError as error:
        raise ValueError(f'{region}: {error}') from None


def prepare_region(job: dict) -> str:
    """Write one region's reference network."""
    region, began = job['region'], time.time()
    metadata_file = job['hydrography'] / f'region={region}' / f'metadata_{region}.parquet'
    network = reference_table(pd.read_parquet(metadata_file, columns=METADATA_COLUMNS), region)
    routing_dir = job['routing'] / f'region={region}'
    routing_dir.mkdir(parents=True, exist_ok=True)
    write_in_place(routing_dir / REFERENCE_NETWORK, network.to_parquet)
    return f'{region}: {network.size:>9,} rivers  {time.time() - began:6.1f} s'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hydrography', type=Path, required=True, help='the published hydrography, only read')
    parser.add_argument('--routing', type=Path, required=True, help='the routing folder, a region=<id> folder per region')
    parser.add_argument('--regions', nargs='+', help='prepare only these regions')
    parser.add_argument('--jobs', type=int, default=None, help='regions prepared at once, default every core')
    args = parser.parse_args()
    args.hydrography, args.routing = args.hydrography.expanduser(), args.routing.expanduser()

    regions = list_regions(args.hydrography, args.regions)
    todo = [r for r in regions if not (args.routing / f'region={r}' / REFERENCE_NETWORK).exists()]
    print(f'{len(regions) - len(todo)} of {len(regions)} regions already have {REFERENCE_NETWORK}', flush=True)
    prepare_all(prepare_region, [{'region': r, 'hydrography': args.hydrography, 'routing': args.routing} for r in todo],
                args.jobs, f'write {REFERENCE_NETWORK} for')
    write_global(args.hydrography, args.routing, REFERENCE_NETWORK)

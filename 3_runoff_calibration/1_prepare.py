"""
Prepare the inputs of the runoff correction into $RUNOFF_INPUTS: the gauges, every river's ERA5 weights, the observed
discharge, daily ERA5 runoff, and the basins trained on. It reads the calibrated network.parquet and the ERA5 grid weights
of the routing folder, so 2_routing_calibration/ must be finished first. Runs rfs_calibration.runoff.training.prepare,
whose options these are; paths come from config.sh.

    python 3_runoff_calibration/1_prepare.py --jobs 28
"""

from rfs_calibration.runoff.training.prepare import main

if __name__ == '__main__':
    main()

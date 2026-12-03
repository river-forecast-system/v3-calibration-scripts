"""
Find the losing rivers from the gauges alone: how much water each reach between nested gauges loses (losses/reaches.parquet),
the gauges marked as losing, and the list the training may give a loss to (losses/enabled.parquet), in $RUNOFF_WORK.
Runs rfs_calibration.runoff.training.reach_losses, whose options these are.

    python 3_runoff_calibration/2_river_losses.py
"""

from rfs_calibration.runoff.training.reach_losses import main

if __name__ == '__main__':
    main()

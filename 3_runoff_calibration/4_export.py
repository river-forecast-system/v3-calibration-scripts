"""
Export a trained trial as the two products of the runoff calibration, in $RUNOFF_WORK/trials/<trial>/:

    runoff_correction.pt     the runoff model weights: every area's network as one batched table, with the ERA5 cells
                             it corrects
    river_losses.parquet     the losing rivers the correction was trained with, and their losses, which production
                             routing must apply (rfs_calibration.runoff.models.production.export_river_losses)

Runs rfs_calibration.runoff.models.production, whose options these are.

    python 3_runoff_calibration/4_export.py --trial <name>
"""

from rfs_calibration.runoff.models.production import main

if __name__ == '__main__':
    main()

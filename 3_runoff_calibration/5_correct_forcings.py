"""
Write corrected ERA5: each year's <year>.zarr corrected by an exported model, in the layout river-route reads unchanged,
so the retrospective routes it as ordinary forcing files. Runs rfs_calibration.runoff.models.apply_production, whose
options these are.

    python 3_runoff_calibration/5_correct_forcings.py --model $RUNOFF_WORK/trials/<trial>/runoff_correction.pt \
        --out <corrected ERA5 folder> --first 1940 --last 2024
"""

from rfs_calibration.runoff.models.apply_production import main

if __name__ == '__main__':
    main()

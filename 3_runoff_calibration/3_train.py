"""
Train the runoff correction: one trial over every planned basin, merged into the trial's scores and its global correction,
in $RUNOFF_WORK/trials/<trial>/. Runs rfs_calibration.runoff.training.run_trial, whose options these are;
run_production.sh runs it with the production settings.

    python 3_runoff_calibration/3_train.py --trial <name> [options]
"""

from rfs_calibration.runoff.training.run_trial import main

if __name__ == '__main__':
    main()

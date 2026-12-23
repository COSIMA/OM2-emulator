# Research scripts (Setonix)

The research code is copied here from the working copy at
`/scratch/pawsey0364/txs156/OM2-emulator/research/`, which the scripts run from: their paths and `sys.path` entries
point there. Only code is copied (`*.py`, `*.slurm`, `*.sh`); logs and figures are not.

- `joint/`: the joint MOM5+CICE emulator.
  - `full.py`: training and free runs.
  - `fast.py`: the coupled step compiled as one function.
  - `train.py`: the pilot and the shared pieces.
  - `holder*.slurm`, `step.sh`: held allocations and their job steps.
  - `diag/`: diagnostics (fold checks, profiles, speed tests).
- `ice/`: the CICE emulator pilot (`pilot.py`: IceStep, its UNet and normalisation).

Synced again 2026-12-23 (every `joint_v*` version up to `joint_v16d`, plus `backup/` and the other research folders), before
the move to Spartan: Setonix /scratch has two failing disks. `joint_v16d/` is the version to train next (MOM5's horizontal
friction, the geostrophic + Ekman surface-current balance, `balance_table.pt` fitted from 1970-2003);
`joint_v16d/rebuild/` rebuilds the `ugrid` files from Mediaflux copies of their inputs.

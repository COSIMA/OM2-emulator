#!/bin/bash
# The ice network's one-step to-ocean fluxes against CICE's, 2005-2018 (coupling_diag.py MODE=iceflux).
#   WEIGHTS=<checkpoint with "ice"> sbatch ice_flux_diag.slurm
#SBATCH --job-name=om2-iceflux
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/joint/ice_flux_diag_%j.log
module load pytorch/2.13.0-rocm7.2.4
# nat.Grid reads the weather cache through emulator_cache/coupler_weather_all_v1.pt -> /tmp/om2-emulator (the jobs stage it there)
mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
export HDF5_USE_FILE_LOCKING=FALSE MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache MODE=iceflux
srun -n 1 -c 64 --gres=gpu:8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint; python -u coupling_diag.py"

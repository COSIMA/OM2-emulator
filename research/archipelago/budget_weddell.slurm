#!/bin/bash
#SBATCH --job-name=om2-arch
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/archipelago/budget_weddell_%j.log
set -euo pipefail
mkdir -p /tmp/om2-emulator
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun -n 1 -c 8 --gres=gpu:1 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; NETWORK=/scratch/pawsey0364/txs156/OM2-emulator/native/flux_pilot/best.pt LAT=-76.1 LON=-56.5 END=4620 OUT=/scratch/pawsey0364/txs156/OM2-emulator/research/archipelago/budget_weddell.npz python -u /scratch/pawsey0364/txs156/OM2-emulator/research/archipelago/budget.py"

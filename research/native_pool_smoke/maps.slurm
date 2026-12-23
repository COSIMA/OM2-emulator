#!/bin/bash
#SBATCH --job-name=om2-pool-maps
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/maps_%j.log
set -euo pipefail
# 1 GCD; reads the training files and the weather straight from /scratch (a 30-day pool touches little of them)
mkdir -p /tmp/om2-emulator
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
srun -N 1 -n 1 --gres=gpu:1 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke; python -u pool_maps.py"

#!/bin/bash
#SBATCH --job-name=om2-ndbg
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/native_test/debug_%j.log
set -euo pipefail
T=/scratch/pawsey0364/txs156/OM2-emulator/research/native_test
mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
ACT="source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $T"
srun -N1 -n1 -c 64 --gres=gpu:1 --exact bash -c "$ACT; python -u debug_step.py"

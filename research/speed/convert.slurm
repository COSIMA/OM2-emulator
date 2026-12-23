#!/bin/bash
#SBATCH --job-name=om2-conv
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/speed/convert_%j.log
set -euo pipefail
mkdir -p /tmp/om2-emulator
for f in coupler_weather_all_v1.pt daily_fields_v5.pt daily_coupler_v4.pt; do ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/$f /tmp/om2-emulator/$f; done
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4


srun -N 1 -n 1 --gres=gpu:1 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/speed; python -u cycle6_to_v6.py"

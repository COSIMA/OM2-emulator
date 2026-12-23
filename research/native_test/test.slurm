#!/bin/bash
#SBATCH --job-name=om2-ntest
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/native_test/test_%j.log
set -euo pipefail
T=/scratch/pawsey0364/txs156/OM2-emulator/research/native_test
mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
ACT="source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $T"
if [ ! -f $T/rerun/1970/.pulled ]; then echo "$(date) synthetic"; srun -N1 -n1 -c 64 --gres=gpu:1 --exact bash -c "$ACT; python -u make_synthetic_1970.py"; fi
srun -N1 -n1 -c8 --gres=gpu:1 --exact bash -c "$ACT; python -u fix_norm.py"
if [ ! -f $T/native/normalisation.pt ]; then echo "$(date) ingest"; srun -N1 -n1 -c 64 --gres=gpu:1 --exact bash -c "$ACT; python -u test_ingest.py"; fi
echo "$(date) train"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun -N1 -n8 -c8 --gres=gpu:8 bash -c "$ACT; python -u test_train.py ${MINUTES:-8}"
echo "$(date) done"

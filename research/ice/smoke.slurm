#!/bin/bash
#SBATCH --job-name=ice-smoke
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=2
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/smoke_%j.log
set -euo pipefail
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export PYTORCH_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
mkdir -p /tmp/ice; for f in ice_year_1970.pt ice_year_1971.pt atm_1970.pt atm_1971.pt stats_1970.pt; do
  B=$(stat -c %s /scratch/pawsey0364/txs156/OM2-emulator/ice/$f); P=$(( (B / 67108864 + 16) / 16 ))
  for i in $(seq 0 15); do dd if=/scratch/pawsey0364/txs156/OM2-emulator/ice/$f of=/tmp/ice/$f bs=64M skip=$((i*P)) seek=$((i*P)) count=$P conv=notrunc,sparse status=none & done; wait
done; df -h /tmp | tail -1
export ICE_DATA=/tmp/ice
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export ICE_SMOKE=1 ICE_RUN=smoke
srun -n $SLURM_NTASKS -c 8 --gres=gpu:8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/ice/pilot.py"

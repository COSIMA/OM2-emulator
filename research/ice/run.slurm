#!/bin/bash
#SBATCH --job-name=ice-run
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/run_%j.log
set -euo pipefail
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export PYTORCH_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
# the training year in node shared memory (tmpfs: one copy, read by all 8 processes; counted once against the job's
# 230 GB). Mapping it from /scratch instead, every process's mapped Lustre pages added up and the job ran out of memory
# (54600712); a node-local NVMe copy doubled the cached data (54598371).
mkdir -p /dev/shm/ice; cp /scratch/pawsey0364/txs156/OM2-emulator/ice/{ice_year_1970.pt,atm_1970.pt,stats_1970.pt} /dev/shm/ice/
df -h /dev/shm | tail -1
export ICE_DATA=/dev/shm/ice
# previously: data read in place from /scratch (memory-mapped, one shared page cache): staging a node-local copy as well
# doubled the cached data and the job ran out of its 230 GB (job 54598371)
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export ICE_RUN=pilot ICE_RESUME=${ICE_RESUME:-}
( while sleep 20; do echo "MEM $(date +%T) $(free -g | awk "/Mem/{print \$3, \$6}")"; done ) &
srun -n $SLURM_NTASKS -c 8 --gres=gpu:8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/ice/pilot.py"

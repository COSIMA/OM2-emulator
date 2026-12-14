#!/bin/bash
# The full joint MOM5+CICE run, training (research/joint/full.py MODE=train) on 8 nodes: carries on from
# native/joint_full/checkpoint.pt; stops cleanly before the time limit and resubmits itself (RESUME marker); when
# training ends (early stopping or MAX_EPOCHS: DONE marker) submits full_eval.slurm. touch joint_full/STOP to halt.
#SBATCH --job-name=om2-full
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=8
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/full_%j.log
set -euo pipefail
export FIRST=1970 LAST=2004
REPO=/software/projects/pawsey0364/txs156/OM2-emulator
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
ICE=/scratch/pawsey0364/txs156/OM2-emulator/ice
WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt

# The weather cache and the training years to every node's NVMe (memory-mapped by its 8 processes), 16 streams each.
START=$(date +%s)
srun -N "$SLURM_NNODES" --ntasks-per-node=1 -c 32 bash -c "
    stage() {   # source destination
        BYTES=\$(stat -c %s \$1); BLOCKS=\$(( (BYTES + 67108863) / 67108864 )); PER=\$(( (BLOCKS + 15) / 16 ))
        if [ \"\$(stat -c %s \$2 2>/dev/null || echo 0)\" != \$BYTES ]; then
            for i in \$(seq 0 15); do dd if=\$1 of=\$2 bs=64M skip=\$((i * PER)) seek=\$((i * PER)) count=\$PER conv=notrunc,sparse status=none & done; wait
        fi
    }
    mkdir -p /tmp/om2-emulator /tmp/om2-native /tmp/om2-joint
    stage $WEATHER /tmp/om2-emulator/coupler_weather_all_v1.pt
    for y in \$(seq ${FIRST:-1970} ${LAST:-1981}); do stage $NATIVE/train_\$y.pt /tmp/om2-native/train_\$y.pt
        stage $ICE/joint3_\$y.pt /tmp/om2-joint/joint3_\$y.pt; stage $ICE/atm_\$y.pt /tmp/om2-joint/atm_\$y.pt; done
    sync
    df -h /tmp | tail -1"
echo "staged in $(( $(date +%s) - START )) s"

export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
srun -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c "mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true"
# HDF5 file locks on /software (NFS) can hang every reader (seen 2026-12-04); the data is read-only.
export DEADLINE=$(date -d "$(SLURM_TIME_FORMAT=standard squeue -j $SLURM_JOB_ID -h -o %e)" +%s) MODE=train   # standard: an inherited SLURM_TIME_FORMAT=relative gives "Tomorrow 21:40"
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint SMOKE=0
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun -N "$SLURM_NNODES" -n "${NTASKS:-$SLURM_NTASKS}" -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint; python -u full.py" || true
echo "$(date): done"
RUNDIR=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_fold
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
if [ -f $RUNDIR/DONE ]; then
    echo "training done: evaluation job $(sbatch --parsable full_eval.slurm)"
elif [ -f $RUNDIR/RESUME ] && [ ! -f $RUNDIR/STOP ]; then
    rm -f $RUNDIR/RESUME
    echo "resubmitted: $(sbatch --parsable full_train.slurm)"
fi

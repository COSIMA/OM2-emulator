#!/bin/bash
# ./step.sh HOLDER train|eval|smoke [JOINT_RUN]: one attempt as a job step in the held allocation (holder.slurm).
# train: every GPU of the allocation (8 or 16 nodes); eval: 2 ranks (test, control); smoke: SMOKE=1 on 8 GPUs. Waits for the staging it needs.
# Cancel with  scancel HOLDER.STEP  (squeue -s); the allocation and its staged data stay.
set -euo pipefail
# no --mem in a GPU allocation (the cli_filter refuses it), and no inherited per-task CPU settings (srun refuses both)
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
H=$1; MODE_=$2; RUNNAME=${3:-joint_fold}
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NODES=$(SLURM_TIME_FORMAT=standard squeue -j $H -h -o %N)
FIRSTNODE=$(scontrol show hostnames "$NODES" | head -n 1)
NN=$(scontrol show hostnames "$NODES" | wc -l)
MARK=STAGED_TRAIN; [ "$MODE_" = eval ] && MARK=STAGED_ALL
until srun --jobid=$H --overlap -N $NN --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/$MARK ]" 2>/dev/null; do sleep 30; done
export DEADLINE=$(date -d "$(SLURM_TIME_FORMAT=standard squeue -j $H -h -o %e)" +%s)
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$H TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$H PYTORCH_ALLOC_CONF=expandable_segments:True
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint JOINT_RUN=$RUNNAME MASTER_ADDR=$FIRSTNODE
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
case $MODE_ in
  train) export MODE=train SMOKE=0; srun --jobid=$H --overlap -N $NN -n $((8 * NN)) -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" || true ;;
  eval)  export MODE=eval SMOKE=0;  srun --jobid=$H --overlap -N 1 -n 2 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" ;;
  smoke) export MODE=train SMOKE=1; srun --jobid=$H --overlap -N 1 -n 8 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" ;;
esac
# after training: the evaluation in the same allocation (staged data, no queue); a resume beyond the allocation's end
# falls back to the queue (full_train.slurm)
if [ "$MODE_" = train ]; then
    RUNDIR=/scratch/pawsey0364/txs156/OM2-emulator/native/$RUNNAME
    if [ -f $RUNDIR/DONE ]; then
        echo "$(date): training done, evaluating"; exec "$0" "$H" eval "$RUNNAME"
    elif [ -f $RUNDIR/RESUME ] && [ ! -f $RUNDIR/STOP ]; then
        rm -f $RUNDIR/RESUME; echo "resubmitted to the queue: $(sbatch --parsable full_train.slurm)"
    fi
fi

#!/bin/bash
# ./memtest.sh HOLDER "4 6 8 10": one full-length update per batch size, each on its own node of the holder, in parallel
H=$1; SIZES=$2
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NODES=($(scontrol show hostnames "$(SLURM_TIME_FORMAT=standard squeue -j $H -h -o %N)"))
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$H TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$H PYTORCH_ALLOC_CONF=expandable_segments:True
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint MODE=train SMOKE=0
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
k=0
for B in $SIZES; do
  N=${NODES[$k]}; k=$((k + 1))
  SHARES=64 MEMTEST=$B MASTER_ADDR=$N MASTER_PORT=$((29600 + B)) srun --jobid=$H --overlap -w $N -N 1 -n 8 -c 8 --gres=gpu:8 \
    bash -c "source $VENV/bin/activate; python -u full.py" > /scratch/pawsey0364/txs156/OM2-emulator/native/logs/memtest_$B.log 2>&1 &
done
wait

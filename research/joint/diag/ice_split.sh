#!/bin/bash
# diag/ice_split.py on one GPU of a holder (staged data): ./diag/ice_split.sh HOLDER
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
H=$1; VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint \
       JOINT_RUN=joint_nomem_e3 PYTORCH_ALLOC_CONF=expandable_segments:True
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
srun --jobid=$H --overlap -N 1 -n 1 -c 8 --gres=gpu:1 bash -c "source $VENV/bin/activate; python -u diag/ice_split.py"

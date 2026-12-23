#!/bin/bash
# oortest.sh JOB NODE GPU WEIGHTS SEED TAG: one out-of-range training window (oortest.py), eager, on one GPU of a held allocation
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; module load pytorch/2.13.0-rocm7.2.4
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint NET_TOTAL=0 OMP_NUM_THREADS=8
srun --jobid=$1 --overlap --network=no_vni -w $2 -N1 -n1 -c14 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=$3 HIP_VISIBLE_DEVICES=0; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16c; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u oortest.py 1995-03-01 x $4 $5" > /scratch/pawsey0364/txs156/OM2-emulator/native/logs/oortest_$6.log 2>&1

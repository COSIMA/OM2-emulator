#!/bin/bash
# one step on the spare GPU of the bare node
module load pytorch/2.13.0-rocm7.2.4
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint JOINT_RUN=joint_v14_test MASTER_ADDR=nid002920 TRITON_CACHE_DIR=/tmp/cc/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/inductor PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15g
exec srun --jobid=55410665 --overlap --network=no_vni -w nid002920 -N1 -n1 -c 56 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=7 HIP_VISIBLE_DEVICES=0; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u hindcast.py"

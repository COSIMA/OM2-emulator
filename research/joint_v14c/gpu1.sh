#!/bin/bash
# a short training on the bare node's spare GPU: batch as in the real run (2 a GPU), to see its memory, speed and that it compiles right
module load pytorch/2.13.0-rocm7.2.4
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint JOINT_RUN=joint_v14c_gpu1 MASTER_ADDR=nid002920 MASTER_PORT=29577 TRITON_CACHE_DIR=/tmp/cc/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/inductor TORCHINDUCTOR_COMPILE_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MODE=train SMOKE=0 MEMTEST=2 UPDATE_SCALE=1 GLOBAL_BATCH=2 NANCHK=1 POOL_SHARE=0 W_LARGE=0
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v14c
exec srun --jobid=55410665 --overlap --network=no_vni -w nid002920 -N1 -n1 -c 56 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=7 HIP_VISIBLE_DEVICES=0; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u full.py"

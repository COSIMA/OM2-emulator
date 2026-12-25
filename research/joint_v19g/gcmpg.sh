#!/bin/bash
# one step compiled against eager on the bare node's spare GPU: gcmp.sh JOB
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; module load pytorch/2.13.0-rocm7.2.4; export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint TORCHINDUCTOR_COMPILE_THREADS=1 TRITON_CACHE_DIR=/tmp/cc_cmpg TORCHINDUCTOR_CACHE_DIR=/tmp/cc_cmpg SHARP="${SHARP:-0.00390625 0.00390625}" NET_TOTAL=${NET_TOTAL:-1} OMP_NUM_THREADS=16
srun --jobid=$1 --overlap --network=no_vni -w nid002920 -N1 -n1 -c56 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=7 HIP_VISIBLE_DEVICES=0; cd /scratch/pawsey0364/txs156/OM2-emulator/research/$2; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u gcmpg.py 1980-04-01 truth"

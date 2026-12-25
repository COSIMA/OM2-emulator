#!/bin/bash
# check.sh JOB NODE GPU FOLDER SCRIPT(gcmp|gcmpg) SHARP: the compiled step against the plain one
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; module load pytorch/2.13.0-rocm7.2.4
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint TORCHINDUCTOR_COMPILE_THREADS=1 NET_TOTAL=${NET_TOTAL:-1} OMP_NUM_THREADS=8 SHARP="$6"; export TRITON_CACHE_DIR=/tmp/cc_$4_$5_$7 TORCHINDUCTOR_CACHE_DIR=/tmp/cc_$4_$5_$7
srun --jobid=$1 --overlap --network=no_vni -w $2 -N1 -n1 -c14 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=$3 HIP_VISIBLE_DEVICES=0; cd /scratch/pawsey0364/txs156/OM2-emulator/research/$4; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u $5.py 1980-04-01 truth" > /scratch/pawsey0364/txs156/OM2-emulator/native/logs/$5_$4_$7.log 2>&1

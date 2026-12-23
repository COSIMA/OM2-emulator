#!/bin/bash
#SBATCH -A pawsey0364 -p work -N 1 -n 1 -c 64 --mem=115G -t 03:00:00 -J v11d-smoke -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11d_smoke_%j.log
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11d
export WILD=${WILD:-1} JOINT_RUN=joint_v11d_smoke OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u smoke_v11b_wild.py"

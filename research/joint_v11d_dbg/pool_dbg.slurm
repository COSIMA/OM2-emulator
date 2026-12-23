#!/bin/bash
#SBATCH -A pawsey0364 -p work -N 1 -n 1 -c 64 --mem=115G -t 00:40:00 -J v11d-pdbg -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11d_pooldbg_%j.log
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11d_dbg
export JOINT_RUN=joint_v11d_dbg WEIGHTS=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v11d_pool/snapshots/epoch_001.pt OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u pool_dbg.py"

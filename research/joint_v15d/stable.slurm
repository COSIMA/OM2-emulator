#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 112 --mem=160G -t 00:10:00 -J stable
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/stable_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15c
srun -c 112 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u maywind.py & SHARP='0 0' python -u stable.py & SHARP='0.00390625 0.00390625' python -u stable.py & SHARP='0.00390625 0' python -u stable.py & wait"

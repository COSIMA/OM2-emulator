#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 64 --mem=120G -t 00:06:00 -J season15
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/season15_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=16; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15c
srun -c 64 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u season15.py 1980-04-01 long'

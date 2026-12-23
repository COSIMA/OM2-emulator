#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 64 --mem=100G -t 00:08:00 -J surf
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/surf_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15e
srun -c 64 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; for q in 0 1 2 3; do python -u surface_check.py 1995 $q & done; wait'

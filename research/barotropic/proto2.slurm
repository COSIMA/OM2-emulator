#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 32 --mem=60G -t 00:15:00 -J baroproto
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/barotropic/proto2_%j.log
module load pytorch/2.13.0-rocm7.2.4
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
srun -c 32 bash -c "export HDF5_USE_FILE_LOCKING=FALSE; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $SLURM_SUBMIT_DIR; python -u proto2.py 1990 1 2>&1 & python -u proto2.py 1990 7 2>&1 & wait"

#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/joint/prep_%A_%a.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=16 HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/joint/prep.py $((1981 + SLURM_ARRAY_TASK_ID))"

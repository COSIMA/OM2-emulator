#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/strocnT_%A_%a.log
module load pytorch/2.13.0-rocm7.2.4
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/ice; python -u strocnT.py $((1970 + SLURM_ARRAY_TASK_ID))"

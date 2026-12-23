#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/flux_pilot/plot/loss_%j.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=2
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/flux_pilot/plot/loss.py"

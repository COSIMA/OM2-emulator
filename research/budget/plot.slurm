#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/budget/plot_%j.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=4
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/budget; python -u plot.py /scratch/pawsey0364/txs156/OM2-emulator/native/freerun/strictpilot_budget_1981_1990/budget.pt 'truth_19*.pt' ross_budget.png"

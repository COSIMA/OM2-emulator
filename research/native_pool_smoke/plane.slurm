#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/plane_%j.log
export SLURM_CPUS_PER_TASK=16
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke; python -u pool_plane.py"

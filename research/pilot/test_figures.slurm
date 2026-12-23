#!/bin/bash
#SBATCH --job-name=om2-test-figures
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/pilot/test_figures_%j.log
set -euo pipefail
export SLURM_CPUS_PER_TASK=$SLURM_TRES_PER_TASK; export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK#cpu=}   # not the submitting shell's
module load pytorch/2.13.0-rocm7.2.4
mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/pilot/test_figures.py"

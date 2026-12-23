#!/bin/bash
#SBATCH --job-name=om2-accept
#SBATCH --account=pawsey0364
#SBATCH --partition=highmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=230G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/acceptance/accept_%j.log
set -euo pipefail
export SLURM_CPUS_PER_TASK=32
srun bash -c "mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/"
ln -sf /scratch/pawsey0364/txs156/OM2-emulator/native/freerun/accessom2_1981_2005/accessom2.pt "$1/accessom2.pt"
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/acceptance/accept.py $1"

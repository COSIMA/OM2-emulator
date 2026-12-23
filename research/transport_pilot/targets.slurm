#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/transport_pilot/targets_%j.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=4 HDF5_USE_FILE_LOCKING=FALSE
srun -n 1 bash -c "mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/"
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/transport_pilot/targets.py \$((1970 + SLURM_PROCID))"

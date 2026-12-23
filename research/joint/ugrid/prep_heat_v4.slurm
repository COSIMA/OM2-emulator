#!/bin/bash
#SBATCH --job-name=om2-heat-v4
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-48
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/prep_heat_v4_%a_%A.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/ugrid
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u prep_heat_v4.py $((1970 + SLURM_ARRAY_TASK_ID))"

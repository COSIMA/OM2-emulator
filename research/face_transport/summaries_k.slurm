#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/dissipation_sweep/../face_transport/summaries_k_%j.log
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=8
# The grid reads the weather cache through a link to /tmp/om2-emulator, where the GPU jobs stage it: link it here.
srun bash -c "mkdir -p /tmp/om2-emulator; ln -sf /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/"
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; bash /scratch/pawsey0364/txs156/OM2-emulator/research/face_transport/summaries_k.sh"

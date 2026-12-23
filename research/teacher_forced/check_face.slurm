#!/bin/bash
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/teacher_forced/check_face_%j.log
mkdir -p /tmp/om2-emulator; cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
export HDF5_USE_FILE_LOCKING=FALSE TORCH_COMPILE_DISABLE=1
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/teacher_forced/check_face.py"

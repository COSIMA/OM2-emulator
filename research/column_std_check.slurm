#!/bin/bash
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/column_std_check_%j.log
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research; python -u column_std_check.py"

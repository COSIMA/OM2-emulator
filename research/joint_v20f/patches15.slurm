#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 32 --mem=40G -t 00:05:00 -J patches
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/patches_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15f
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u patches15.py"

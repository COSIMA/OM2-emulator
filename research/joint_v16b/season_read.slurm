#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 16 --mem=20G -t 00:04:00 -J season_read
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/season_read_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15f
srun -c 16 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u season_read.py"

#!/bin/bash
#SBATCH -A pawsey0364 -p work -N1 -n1 -c 8 --mem=16G -t 00:03:00 -J early
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/early_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15e
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u early.py"

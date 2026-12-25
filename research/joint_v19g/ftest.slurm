#!/bin/bash
#SBATCH -p debug -A pawsey0364 -n1 -c32 -t 00:15:00 -J ftest -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/ftest_%j.log
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16c
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u -I fwhere.py; python -u -I ftest.py"

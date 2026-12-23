#!/bin/bash
#SBATCH -p debug -A pawsey0364 -n1 -c8 -t 00:20:00 -J geoek -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/geoek_%j.log
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16d
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; MONTHS=1 python -u -I -W ignore geoek.py output040 output042"

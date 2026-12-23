#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 128 --mem=220G -t 00:08:00 -J smoke_v14
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/smoke_v14_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15e
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
srun -c 128 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=60; FRESH=1 python -u smoke_v14.py grad 2>&1 | sed s,SMOKE,SMOKE_FRESH, & NET_TOTAL=1 python -u smoke_v14.py grad & wait"

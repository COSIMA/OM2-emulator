#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 --ntasks-per-node=1 -c 128 --mem=220G -t 00:15:00 -J swap
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/swap_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15c
srun -N1 -n1 -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=60 NET_TOTAL=1; python -u swap.py 1980-04-01 truth d3803_a60_e14_1.pt & wait'

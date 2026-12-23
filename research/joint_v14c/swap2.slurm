#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 128 --mem=220G -t 00:10:00 -J swap2
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/swap2_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v14c
srun -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=28; for k in onlyareavol onlysnow onlyrest onlyfluxes; do python -u swap2.py 1980-06-30 $k d3833_a90_e14_1.pt & done; OMP_NUM_THREADS=8 python -u poolmelt.py & wait'

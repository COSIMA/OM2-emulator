#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N2 -n2 --ntasks-per-node=1 -c 128 --mem=220G -t 00:15:00 -J swap
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/swap_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15g
srun -N2 -n2 -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; D=1980-05-31; F=d3803_a60_e14_1.pt; [ $SLURM_PROCID = 1 ] && D=1980-06-30 && F=d3833_a90_e14_1.pt; export OMP_NUM_THREADS=28; for k in truth driftice driftocean both; do python -u swap.py $D $k $F & done; wait'

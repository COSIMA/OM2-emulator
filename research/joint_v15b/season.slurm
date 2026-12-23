#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N2 -n2 --ntasks-per-node=1 -c 128 --mem=220G -t 00:15:00 -J season
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/season_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15b
srun -N2 -n2 -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; D=1995-06-15; [ $SLURM_PROCID = 1 ] && D=1995-11-01; export OMP_NUM_THREADS=28; for k in ctl nowater double noheat; do python -u season.py $D $k & done; [ $SLURM_PROCID = 0 ] && python -u season.py 1980-04-01 long & wait'

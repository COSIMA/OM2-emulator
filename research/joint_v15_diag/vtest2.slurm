#!/bin/bash
#SBATCH -A pawsey0364 -p work -N1 -n1 -c 128 --mem=120G -t 00:30:00 -J vtest2
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/vtest2_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15_diag
srun -N1 -n1 -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export NET_TOTAL=0 OMP_NUM_THREADS=16; for r in "joint_v15_bare 023" "joint_v15_pool 014"; do for c in ctl sss sst both; do python -u vtest2.py 2004-03-01 $c $r & done; done; wait; python -u vsum2.py joint_v15_bare joint_v15_pool'

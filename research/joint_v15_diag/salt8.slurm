#!/bin/bash
#SBATCH -A pawsey0364 -p work -N1 -n1 --ntasks-per-node=1 -c 128 --mem=220G -t 00:15:00 -J salt
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/salt8_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15_diag
srun -N1 -n1 -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export NET_TOTAL=0 OMP_NUM_THREADS=30; for x in "1980-10-18 drift d3943_a200_e14_1.pt" "1980-10-18 truth x" "1981-01-26 drift d4043_a300_e14_1.pt" "1981-01-26 truth x"; do python -u salt8.py $x & done; wait'

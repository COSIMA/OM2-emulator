#!/bin/bash
#SBATCH --job-name=budget
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/range_check_%j.log
# sbatch --export=ALL,VERSION=joint_v9,POOL_STATE=...,SNAP=...,CELL=j,i,DAYS=n budget_one.slurm
module load pytorch/2.13.0-rocm7.2.4
export OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/joint/budget/range_check.py"

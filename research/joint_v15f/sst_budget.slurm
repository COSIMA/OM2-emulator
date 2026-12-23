#!/bin/bash
#SBATCH --job-name=v7-sst
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=00:40:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v7_sst_%A_%a.log
D=(10777 4616)
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v10
export WIN=${D[$SLURM_ARRAY_TASK_ID]} OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u sst_budget.py"

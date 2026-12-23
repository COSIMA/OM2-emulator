#!/bin/bash
#SBATCH --job-name=v5-where
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=00:45:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v5_where_%A_%a.log
D=(2004-01-11 2004-01-30 2004-06-01 2004-09-04)
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v5
export OMP_NUM_THREADS=32 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u where_grows.py ../../native/joint_v5/check_e1.pt ${D[$SLURM_ARRAY_TASK_ID]} 30"

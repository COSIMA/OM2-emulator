#!/bin/bash
#SBATCH --job-name=v7-large
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v7_large_%A_%a.log
D=(10777 10745 12355 12359)
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v10
export WIN=${D[$SLURM_ARRAY_TASK_ID]} OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u pull_large.py"

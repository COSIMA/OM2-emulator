#!/bin/bash
#SBATCH --job-name=v6-rest
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v6_rest_%a.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v6
export OMP_NUM_THREADS=32 HDF5_USE_FILE_LOCKING=FALSE
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u prep_rest.py $((1970 + SLURM_ARRAY_TASK_ID))"

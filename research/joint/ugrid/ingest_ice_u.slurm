#!/bin/bash
#SBATCH --job-name=om2-ice-u
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --array=0-48
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/ingest_ice_u_%a_%A.log
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/ugrid
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u ingest_ice_u.py $((1970 + SLURM_ARRAY_TASK_ID))"

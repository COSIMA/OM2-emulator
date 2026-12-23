#!/bin/bash
#SBATCH --job-name=om2-fitbal
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/fitbal_all_%j.log
module load pytorch/2.13.0-rocm7.2.4
export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16d
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; WORKERS=24 python -u -I -W ignore fitbal_all.py $(for k in $(seq 0 135); do printf "output%03d " $k; done)"

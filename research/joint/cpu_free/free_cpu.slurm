#!/bin/bash
#SBATCH --job-name=cpufree
#SBATCH --account=pawsey0364
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/cpufree_%x_%j.log
# sbatch -p work -t 24:00:00 -J <name> --export=ALL,CODE=..,RUN_NAME=..[,DAYS=n] free_cpu.slurm
module load pytorch/2.13.0-rocm7.2.4
export OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/joint/cpu_free/free_cpu.py"

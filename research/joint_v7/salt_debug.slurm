#!/bin/bash
#SBATCH --job-name=v7-saltd
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=110G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v7_salt_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v7
export OMP_NUM_THREADS=32 HDF5_USE_FILE_LOCKING=FALSE
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u ../joint/figs/surface_mixing.py"

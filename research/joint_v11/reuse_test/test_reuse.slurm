#!/bin/bash
#SBATCH --job-name=reuse
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11_reuse_test_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11/reuse_test
export OMP_NUM_THREADS=16 HDF5_USE_FILE_LOCKING=FALSE MODE=eval
srun -c 16 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u test_reuse.py"

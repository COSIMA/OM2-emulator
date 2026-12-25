#!/bin/bash
#SBATCH --job-name=v9-heat
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v9_heat_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v10
export POOL_STATE=/scratch/pawsey0364/txs156/OM2-emulator/native/v9_push_states/d6549_a170_e9_9.pt SNAP=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v10_pool/snapshots/epoch_009.pt DAYS=14 CELLS="165,26;166,26" OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u heat_budget.py"

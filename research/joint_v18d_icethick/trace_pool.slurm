#!/bin/bash
#SBATCH --job-name=v9-trace
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v9_trace_%A_%a.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v10
F=$(ls /scratch/pawsey0364/txs156/OM2-emulator/native/v9_trace_states/*.pt | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p"); D=$(basename $F | cut -d_ -f1 | tr -dc 0-9)
export POOL_STATE=$F SNAP=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v10_pool/snapshots/epoch_005.pt DAYS=20
export START=$(date -d "1970-01-01 + $D days" +%F) OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
echo "from $F ($START)"
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u trace_pool.py"

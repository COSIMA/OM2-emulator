#!/bin/bash
#SBATCH --job-name=v7-trace
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=115G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v7_trace_%A_%a.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v10
export SNAP=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v7_without/snapshots/epoch_004.pt
export START=$(date -d "2004-01-11 + $((SLURM_ARRAY_TASK_ID * ${EVERY:-39})) days" +%F) OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u trace_blowup.py"

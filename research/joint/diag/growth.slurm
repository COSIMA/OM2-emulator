#!/bin/bash
#SBATCH --job-name=om2-growth
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/growth_%j.log
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/diag
module load pytorch/2.13.0-rocm7.2.4
source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate
export JOINT_RUN=joint_fold MIOPEN_FIND_MODE=FAST HDF5_USE_FILE_LOCKING=FALSE PYTORCH_ALLOC_CONF=expandable_segments:True
export MIOPEN_USER_DB_PATH=/tmp/miopen_$SLURM_JOB_ID TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
START=true HIP_VISIBLE_DEVICES=0 python -u growth.py > ../../../native/logs/growth_true_$SLURM_JOB_ID.log 2>&1 &
START=state_test_540.pt HIP_VISIBLE_DEVICES=1 python -u growth.py > ../../../native/logs/growth_drift_$SLURM_JOB_ID.log 2>&1 &
wait

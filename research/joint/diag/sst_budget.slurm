#!/bin/bash
#SBATCH --job-name=om2-sstbud
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:3
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/sstbud_%j.log
module load pytorch/2.13.0-rocm7.2.4
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
V=/software/projects/pawsey0364/txs156/venvs/om2-emulator; L=/scratch/pawsey0364/txs156/OM2-emulator/native/logs
mkdir -p /tmp/om2-emulator; cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
export JOINT_RUN=joint_bias_vb MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db HDF5_USE_FILE_LOCKING=FALSE PYTORCH_ALLOC_CONF=expandable_segments:True
for s in true state_test_2550.pt state_control_2010.pt; do
  srun --overlap -n1 -c8 --gres=gpu:1 bash -c "export START=$s; source $V/bin/activate; python -u diag/sst_budget.py" > $L/sstbud_${s%%.pt}_$SLURM_JOB_ID.log 2>&1 &
done
wait

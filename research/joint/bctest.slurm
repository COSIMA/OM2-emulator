#!/bin/bash
#SBATCH --job-name=om2-bctest
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/bctest_%j.log
module load pytorch/2.13.0-rocm7.2.4
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) MASTER_PORT=29511
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
L=/scratch/pawsey0364/txs156/OM2-emulator/native/bctest.list
for S in 4 8; do
  srun -N 2 --ntasks-per-node=1 bash -c "rm -rf /tmp/bctest"
  srun -N 2 --ntasks-per-node=$S -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u stage_bcast.py $L" 2>&1 | grep -v Warning | tail -3
  echo "streams $S done"
done
srun -N 2 --ntasks-per-node=1 bash -c "ls -l /tmp/bctest | awk '{s+=\$5} END {print \$(hostname), s/1e9, \"GB\"}'; cmp /tmp/bctest/joint3_1991.pt /scratch/pawsey0364/txs156/OM2-emulator/ice/joint3_1991.pt && echo identical"

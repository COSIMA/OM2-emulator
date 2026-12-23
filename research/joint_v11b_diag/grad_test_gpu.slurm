#!/bin/bash
#SBATCH --job-name=v11b-grad
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --exclude=nid002984
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11b_gradgpu_%j.log
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11b_diag
C=(none sst col uv eta out uv,sst,col,eta,out)
for k in 0 1 2 3 4 5 6; do
  O=${C[$k]}; [ $O = none ] && O=
  bash -c "export ROCR_VISIBLE_DEVICES=$k DEV=cuda OFF=$O JOINT_RUN=joint_v11b_diag_run NDAYS=10 STARTS=1985-03-10,1999-09-20,1992-12-01 WEIGHTS=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v11b_bare/snapshots/epoch_017.pt OMP_NUM_THREADS=8 HDF5_USE_FILE_LOCKING=FALSE; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u grad_test.py" > /scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11b_gradgpu_${SLURM_JOB_ID}_$k.log 2>&1 &
done
wait

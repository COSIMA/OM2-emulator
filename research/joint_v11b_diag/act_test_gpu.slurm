#!/bin/bash
#SBATCH --job-name=v11b-act
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:40:00
#SBATCH --exclude=nid002984
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11b_act_%j.log
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11b_diag
R=/scratch/pawsey0364/txs156/OM2-emulator/native
W=($R/joint_v11b_bare/snapshots/epoch_003.pt $R/joint_v11b_bare/snapshots/epoch_007.pt $R/joint_v11b_bare/snapshots/epoch_011.pt $R/joint_v11b_bare/snapshots/epoch_014.pt $R/joint_v11b_bare/snapshots/epoch_016.pt $R/joint_v11b_bare/snapshots/epoch_018.pt $R/joint_v11b_pool/snapshots/epoch_011.pt $R/joint_v11b_pool/snapshots/epoch_018.pt)
for k in 0 1 2 3 4 5 6 7; do
  bash -c "export ROCR_VISIBLE_DEVICES=$k JOINT_RUN=joint_v11b_diag_run WEIGHTS=${W[$k]} OMP_NUM_THREADS=8 HDF5_USE_FILE_LOCKING=FALSE; source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u act_test.py" > $R/logs/v11b_act_${SLURM_JOB_ID}_$k.log 2>&1 &
done
wait

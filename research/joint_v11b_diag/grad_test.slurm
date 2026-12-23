#!/bin/bash
#SBATCH -A pawsey0364 -p work -N 1 -c 64 --mem=200G -t 03:00:00 -J v11b-grad -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11b_grad_%A_%a.log
#SBATCH --array=0-5
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11b_diag
C=(none sst col uv eta out)
O=${C[$SLURM_ARRAY_TASK_ID]}; [ $O = none ] && O=
export OFF=$O JOINT_RUN=joint_v11b_diag_run WEIGHTS=/scratch/pawsey0364/txs156/OM2-emulator/native/joint_v11b_bare/snapshots/epoch_017.pt OMP_NUM_THREADS=64 HDF5_USE_FILE_LOCKING=FALSE
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u grad_test.py"

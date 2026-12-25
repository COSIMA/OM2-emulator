#!/bin/bash
#SBATCH --job-name=om2-vtests
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/vtests_%j.log
# the Dardanelles perturbation test (joint_bias, epoch 26; GPU 0), the free runs with the velocity bound
# (joint_bias_vb: the same weights; GPUs 1-2), the unbounded runs' failure cells (CPU)
module load pytorch/2.13.0-rocm7.2.4
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
V=/software/projects/pawsey0364/txs156/venvs/om2-emulator
L=/scratch/pawsey0364/txs156/OM2-emulator/native/logs
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID \
       TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID TORCHINDUCTOR_COMPILE_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE \
       PYTORCH_ALLOC_CONF=expandable_segments:True MASTER_ADDR=$(hostname) MASTER_PORT=29640
# the coupler's weather file, as the holders stage it (native_pool.WEATHER_PATH links to /tmp)
mkdir -p /tmp/om2-emulator
cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
srun --overlap -n1 -c8 --gres=gpu:1 bash -c "export JOINT_RUN=joint_bias MODE=eval; source $V/bin/activate; python -u diag/perturb_dard.py" > $L/perturb_dard_$SLURM_JOB_ID.log 2>&1 &
srun --overlap -n2 -c8 --gres=gpu:2 bash -c "export JOINT_RUN=joint_bias_vb MODE=eval SMOKE=0; source $V/bin/activate; python -u full.py" > $L/eval_vb_$SLURM_JOB_ID.log 2>&1 &
srun --overlap -n1 -c4 bash -c "export JOINT_RUN=joint_bias; source $V/bin/activate; python -u diag/hotcells.py" > $L/hotcells_bias_$SLURM_JOB_ID.log 2>&1 &
wait

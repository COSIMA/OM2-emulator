#!/bin/bash
# speed tests of full.py's update on one dev node (fulltest.py: profiled second update; ICE_COMPILE=1 compiles the ice UNet)
#SBATCH --job-name=om2-speed
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/speed_%j.log
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/scratch/pawsey0364/txs156/OM2-emulator/ice MODE=train SMOKE=0 SHARES=64 MEMTEST=4
mkdir -p /tmp/om2-emulator; W=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt
B=$(stat -c %s $W); PER=$(( (B / 67108864 + 16) / 16 ))
for i in $(seq 0 15); do dd if=$W of=/tmp/om2-emulator/coupler_weather_all_v1.pt bs=64M skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc,sparse status=none & done; wait
echo "weather staged"
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(hostname) MASTER_PORT=29700
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
for IC in 1; do
  rm -rf ../../native/joint_memtest_4
  echo "=== ICE_COMPILE=$IC"
  ICE_COMPILE=$IC srun -N 1 -n 8 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u fulltest.py" 2>&1 | grep -vE "MIOpen|sysfs|Warning|warn|mm = lambda|same = torch"
done

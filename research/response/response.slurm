#!/bin/bash
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/response/response_%j.log
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
NET=$NATIVE/strict_pilot/epoch59.pt
OUT=/scratch/pawsey0364/txs156/OM2-emulator/research/response/strict59
mkdir -p /tmp/om2-emulator /tmp/om2-native
cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
cp $NATIVE/train_1980.pt $NATIVE/train_1981.pt /tmp/om2-native/
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export PYTORCH_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
srun -N 1 -n 1 -c 64 --gres=gpu:8 bash -c "source $VENV/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/response
for i in 0 1 2 3 4 5 6 7; do
  HIP_VISIBLE_DEVICES=\$i SLURM_NTASKS=1 SLURM_PROCID=0 SLURM_LOCALID=0 python -u response.py $NET \$i $OUT > /tmp/resp_\$i.out 2>&1 &
done; wait
for i in 0 1 2 3 4 5 6 7; do grep -v agent.cpp /tmp/resp_\$i.out | grep -E 'done|Error|error' | tail -2; done
python -u summarise.py $OUT"

#!/bin/bash
#SBATCH --job-name=om2-dnan
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/seasonality_check_%j.log
set -euo pipefail
C=/scratch/pawsey0364/txs156/OM2-emulator/cache; mkdir -p /tmp/om2-emulator
for f in coupler_weather_all_v1.pt daily_fields_v4.pt daily_coupler_v3.pt; do
  SRC=$C/$f; DST=/tmp/om2-emulator/$f; BYTES=$(stat -c %s $SRC); touch $SRC
  if [ "$(stat -c %s $DST 2>/dev/null || echo 0)" != "$BYTES" ]; then
    BLOCKS=$(( (BYTES + 67108863) / 67108864 )); PER=$(( (BLOCKS + 15) / 16 ))
    for i in $(seq 0 15); do dd if=$SRC of=$DST bs=64M skip=$((i*PER)) seek=$((i*PER)) count=$PER conv=notrunc,sparse status=none & done; wait
  fi
  [ "$(stat -c %s $DST)" = "$BYTES" ] || { echo "staging $f failed"; exit 1; }
done
echo "caches staged"
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
R=/scratch/pawsey0364/txs156/OM2-emulator/research
act="source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $R"
srun -N 1 -n 1 -c 64 --gres=gpu:1 --exact bash -c "$act; python -u seasonality_check.py"

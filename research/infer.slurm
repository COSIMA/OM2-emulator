#!/bin/bash
#SBATCH --job-name=om2-infer
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/infer_%j.log
set -euo pipefail
WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt; WEATHER_BYTES=102126679702
touch "$WEATHER"; LOCAL=/tmp/om2-emulator/coupler_weather_all_v1.pt; mkdir -p /tmp/om2-emulator
if [ "$(stat -c %s "$LOCAL" 2>/dev/null || echo 0)" != "$WEATHER_BYTES" ]; then
  BLOCKS=$(( (WEATHER_BYTES + 67108863) / 67108864 )); PER=$(( (BLOCKS + 15) / 16 ))
  for i in $(seq 0 15); do dd if="$WEATHER" of="$LOCAL" bs=64M skip=$((i*PER)) seek=$((i*PER)) count=$PER conv=notrunc,sparse status=none & done; wait
fi
[ "$(stat -c %s "$LOCAL")" = "$WEATHER_BYTES" ] || { echo "staging failed"; exit 1; }
echo "weather staged"
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
R=/scratch/pawsey0364/txs156/OM2-emulator/research
run() { srun -N 1 -n 1 -c 8 --gres=gpu:1 --exact bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd $R; python -u $*" & }
S2=/software/projects/pawsey0364/txs156/OM2-emulator/runs/unet_coupled_restoring_seed42/deterministic/weights.pt
run infer_tests.py s2 $S2 none
run infer_tests.py s2 $S2 lap:0.02
run infer_tests.py s2 $S2 lap:0.05
run infer_tests.py s2 $S2 bih:0.002
run infer_tests.py s2 $S2 bih:0.005
run infer_tests.py s2 $S2 bih:0.01
run infer_tests.py s2 $S2 bih:0.02
run noise_gain.py s2 $S2
wait
for w in s1:/software/projects/pawsey0364/txs156/OM2-emulator/runs/unet_coupled_restoring_seed42/shared/weights.pt r11:/software/projects/pawsey0364/txs156/OM2-emulator/runs/screen_run11/shared/weights.pt r10:/software/projects/pawsey0364/txs156/OM2-emulator/runs/screen_run10/shared/weights.pt r09:/software/projects/pawsey0364/txs156/OM2-emulator/runs/screen_run09/shared/weights.pt; do run noise_gain.py ${w%%:*} ${w#*:}; done
run infer_tests.py s1 /software/projects/pawsey0364/txs156/OM2-emulator/runs/unet_coupled_restoring_seed42/shared/weights.pt bih:0.005
run infer_tests.py s1 /software/projects/pawsey0364/txs156/OM2-emulator/runs/unet_coupled_restoring_seed42/shared/weights.pt bih:0.01
run infer_tests.py r11 /software/projects/pawsey0364/txs156/OM2-emulator/runs/screen_run11/shared/weights.pt bih:0.01
wait

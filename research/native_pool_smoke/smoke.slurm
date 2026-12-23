#!/bin/bash
#SBATCH --job-name=om2-pool-smoke
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke/smoke_%j.log
set -euo pipefail
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
srun -N 1 --ntasks-per-node=1 -c 32 bash -c "
    mkdir -p /tmp/om2-emulator /tmp/om2-native
    stage() { BYTES=\$(stat -c %s \$1); BLOCKS=\$(( (BYTES + 67108863) / 67108864 )); PER=\$(( (BLOCKS + 15) / 16 ))
              [ \"\$(stat -c %s \$2 2>/dev/null || echo 0)\" = \$BYTES ] && return
              for i in \$(seq 0 15); do dd if=\$1 of=\$2 bs=64M skip=\$((i * PER)) seek=\$((i * PER)) count=\$PER conv=notrunc,sparse status=none & done; wait; }
    stage /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/coupler_weather_all_v1.pt
    for y in 1970 1971 1972 1973 1974 1975 1976; do stage $NATIVE/train_\$y.pt /tmp/om2-native/train_\$y.pt; done"
echo "$(date) staged"
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export TRITON_CACHE_DIR=/tmp/triton_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun -N 1 -n 8 -c 8 --gres=gpu:8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/native_pool_smoke; python -u smoke.py"
echo "$(date) done"

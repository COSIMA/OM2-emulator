#!/bin/bash
#SBATCH --job-name=om2-speed
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/speed/bench_%j.log
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
mkdir -p /tmp/om2-emulator /tmp/om2-native
cp /scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt /tmp/om2-emulator/
cp $NATIVE/train_1980.pt $NATIVE/train_1981.pt /tmp/om2-native/
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
export PYTORCH_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE
mkdir -p /tmp/miopen; cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
module load pytorch/2.13.0-rocm7.2.4
srun -N 1 -n 1 -c 64 --gres=gpu:8 bash -c "source $VENV/bin/activate; cd /scratch/pawsey0364/txs156/OM2-emulator/research/speed
i=0
for v in '1 eager' '8 eager' '1 all' '1 eager-old' '8 eager-old'; do
  set -- \$v; SRC=/software/projects/pawsey0364/txs156/OM2-emulator/src; case \$2 in *-old) SRC=/scratch/pawsey0364/txs156/OM2-emulator/research/speed/src_old;; esac
  SRC=\$SRC HIP_VISIBLE_DEVICES=\$i SLURM_NTASKS=1 SLURM_PROCID=0 SLURM_LOCALID=0 TRITON_CACHE_DIR=/tmp/triton_\$i TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_\$i \
    python -u bench.py \$1 \$2 30 > /tmp/bench_\$i.out 2>&1 &
  i=\$((i+1))
done
wait
for j in 0 1 2 3 4; do grep -v agent.cpp /tmp/bench_\$j.out | grep -E '^B=|Error' | tail -3; done"
cp -rn /tmp/miopen/db/. /scratch/pawsey0364/txs156/.miopen_cache/db/ 2>/dev/null; ls /scratch/pawsey0364/txs156/.miopen_cache/

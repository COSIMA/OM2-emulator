#!/bin/bash
# A 16-node allocation held for 24 h, for training / evaluation attempts as job steps (step.sh): a step can be
# cancelled and rerun at once, no queue, and the data staged here (1970-2018, the weather cache, the MIOpen cache) stay
# on every node's NVMe for every step. Steps are launched by this script itself (not from a login node, whose
# processes may die overnight): it runs each command file dropped in native/holder_cmd/n<nodes>/ (e.g. a line
# "./step.sh $SLURM_JOB_ID train joint_full"), in the background, logging to native/logs/step_<name>_<jobid>.log.
#   sbatch holder.slurm;  echo './step.sh $SLURM_JOB_ID train joint_fold' > native/holder_cmd/n16/train.cmd
#SBATCH --job-name=om2-v5ab
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=02:00:00
#SBATCH --exclude=nid002984
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v5ab_%j.log
set -euo pipefail
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
ICE=/scratch/pawsey0364/txs156/OM2-emulator/ice
WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt
START=$(date +%s)
srun -N "$SLURM_NNODES" --ntasks-per-node=1 -c 64 bash -c "
    # 8 files at a time x 8 dd streams each (64 reads in flight per node): one file at a time x 16 streams read
    # 1.66 GB/s a node (1.15 TB in 694 s, 2026-12-13)
    stage() {   # source destination
        BYTES=\$(stat -c %s \$1); BLOCKS=\$(( (BYTES + 67108863) / 67108864 )); PER=\$(( (BLOCKS + 7) / 8 ))
        if [ \"\$(stat -c %s \$2 2>/dev/null || echo 0)\" != \$BYTES ]; then
            for i in \$(seq 0 7); do dd if=\$1 of=\$2 bs=64M skip=\$((i * PER)) seek=\$((i * PER)) count=\$PER conv=notrunc,sparse status=none & done; wait
        fi
    }
    export -f stage
    mkdir -p /tmp/om2-emulator /tmp/om2-native /tmp/om2-joint /tmp/miopen
    cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
    T0=\$(date +%s)
    list() { for y in \$(seq \$1 \$2); do echo $NATIVE/train_\$y.pt /tmp/om2-native/train_\$y.pt
        echo $ICE/joint3_\$y.pt /tmp/om2-joint/joint3_\$y.pt; echo $ICE/atm_\$y.pt /tmp/om2-joint/atm_\$y.pt; done; }
    { echo $WEATHER /tmp/om2-emulator/coupler_weather_all_v1.pt; list 1970 2004; } | xargs -P 8 -n 2 bash -c 'stage \$0 \$1'
    sync; touch /tmp/om2-joint/STAGED_TRAIN; echo \"\$(hostname) training years staged in \$(( \$(date +%s) - T0 )) s\"
    list 2005 2018 | xargs -P 8 -n 2 bash -c 'stage \$0 \$1'
    sync; touch /tmp/om2-joint/STAGED_ALL; echo \"\$(hostname) all staged in \$(( \$(date +%s) - T0 )) s\"
    df -h /tmp | tail -1" &
STAGE=$!
# tests A and B (2026-12-17), a node each, from epoch 26: A the ocean's spectral weight 2 -> 8; B weight 2, half of it region by region
read -r N1 N2 <<< "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
S=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v5/step.sh
export NANCHK=1 GLOBAL_BATCH=16 UPDATE_SCALE=3
SPEC_WEIGHT=8 EXCLUDE=$N2 $S $SLURM_JOB_ID train joint_v5_testA > $NATIVE/logs/step_testA_$SLURM_JOB_ID.log 2>&1 &
A=$!
SPEC_TILES=1 EXCLUDE=$N1 $S $SLURM_JOB_ID train joint_v5_testB > $NATIVE/logs/step_testB_$SLURM_JOB_ID.log 2>&1 &
B=$!
wait $A || true; wait $B || true
echo "$(date): both tests ended"; kill $STAGE 2>/dev/null || true

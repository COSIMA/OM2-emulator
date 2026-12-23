#!/bin/bash
# A 16-node allocation held for 24 h, for training / evaluation attempts as job steps (step.sh): a step can be
# cancelled and rerun at once, no queue, and the data staged here (1970-2018, the weather cache, the MIOpen cache) stay
# on every node's NVMe for every step. Steps are launched by this script itself (not from a login node, whose
# processes may die overnight): it runs each command file dropped in native/holder_cmd/n<nodes>/ (e.g. a line
# "./step.sh $SLURM_JOB_ID train joint_full"), in the background, logging to native/logs/step_<name>_<jobid>.log.
#   sbatch holder.slurm;  echo './step.sh $SLURM_JOB_ID train joint_fold' > native/holder_cmd/n16/train.cmd
#SBATCH --job-name=om2-hold
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=16
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/hold_%j.log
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
CMD=/scratch/pawsey0364/txs156/OM2-emulator/native/holder_cmd/n$SLURM_NNODES     # its own queue: holders of other sizes
mkdir -p $CMD
# the follow-up of joint_v4 (2026-12-16): resumes it from native/joint_v4/checkpoint.pt (submit with
# --dependency=afterany:<the holder it runs in>, so two allocations never train it at once)
[ -f $NATIVE/joint_v4/DONE ] || echo 'FRESH=1 NANCHK=1 UGRID=1 UGRID_TAU=1 ETA=1 NEWICE=1 REBIN=1 FRAZIL_NOW=1 AUG_P=0.5 CHK_AUG_P=0 CHECKER_WEIGHT=0 CHK_DAMP_DAYS=0 EPOCHS=200 /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v4/step.sh $SLURM_JOB_ID train joint_v4' > $CMD/joint_v4_resume.cmd
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint
while true; do
    for f in $CMD/*.cmd; do
        [ -e "$f" ] || continue
        name=$(basename $f .cmd); mv $f $f.taken
        echo "$(date): $name: $(cat $f.taken)"
        (eval "$(cat $f.taken)") > /scratch/pawsey0364/txs156/OM2-emulator/native/logs/step_${name}_$SLURM_JOB_ID.log 2>&1 &
    done
    sleep 15
done
echo "staged 1970-2018 in $(( $(date +%s) - START )) s"

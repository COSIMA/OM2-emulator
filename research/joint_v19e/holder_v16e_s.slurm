#!/bin/bash
# v16d on Setonix after the disk failures (2026-12-23). Two nodes: joint_v16e_oor (the out-of-range windows) on one,
# joint_v16e_base (the same v16d code without them) on the other, 7 GPUs each (batch 14), fresh from random weights,
# training 1970-1994, validating on 1995 (the rebuilt corner files reach 1995 so far).
# STANDING RULE (2026-12-23): no I/O on OSTs 22-29, 50, 51 (failing disks). stage() refuses any file with a stripe there.
# Each node's 8th GPU runs the compiled-step checks first (gcmp on one node, gcmpg on the other); if either fails, both
# trainings are stopped. Free runs are not run here: their test years (2005-2018) sit on the failing disks until
# copies arrive in native/test_healthy and ice/test_healthy.
#SBATCH --job-name=om2-v16e-s
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=04:00:00
#SBATCH --exclude=nid002984
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v16e_s_%j.log
set -euo pipefail
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
ICE=/scratch/pawsey0364/txs156/OM2-emulator/ice
WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt
CH=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16e
START=$(date +%s)
[ -e $CH/CHECK_FAILED ] && { echo "CHECK_FAILED is there: not running"; exit 0; }
# the chain: the next job queued now, to start when this one ends; STOP_CHAIN_S ends it, so does a job that starts under
# 30 min after the one before it
LAST=$(cat $CH/CHAIN_S_LAST_START 2>/dev/null || echo 0); echo $START > $CH/CHAIN_S_LAST_START
if [ ! -e $CH/STOP_CHAIN_S ] && [ $((START - LAST)) -gt 1800 ]; then
    MYJOB=$SLURM_JOB_ID; NEXT=$( unset ${!SLURM_@}; sbatch --parsable --dependency=afterany:$MYJOB $CH/holder_v16e_s.slurm ) && echo "$(date): next job $NEXT queued after this one" || echo "$(date): COULD NOT queue the next job"
else echo "$(date): chain ends here (STOP_CHAIN_S, or the job before started under 30 min ago)"; fi
srun -N "$SLURM_NNODES" --ntasks-per-node=1 -c 64 bash -c "
    stage() {   # source destination; never reads a file with a stripe on the failing targets
        if lfs getstripe -y \$1 | grep -oE 'l_ost_idx: *[0-9]+' | grep -qE ' (2[2-9]|50|51)\$'; then echo \"REFUSED (failing disk): \$1\"; return 0; fi
        BYTES=\$(stat -c %s \$1); BLOCKS=\$(( (BYTES + 67108863) / 67108864 )); PER=\$(( (BLOCKS + 7) / 8 ))
        if [ \"\$(stat -c %s \$2 2>/dev/null || echo 0)\" != \$BYTES ]; then
            for i in \$(seq 0 7); do dd if=\$1 of=\$2 bs=64M skip=\$((i * PER)) seek=\$((i * PER)) count=\$PER conv=notrunc,sparse status=none & done; wait
        fi
    }
    export -f stage
    mkdir -p /tmp/om2-emulator /tmp/om2-native /tmp/om2-joint /tmp/miopen
    cp -r /scratch/pawsey0364/txs156/.miopen_cache/. /tmp/miopen/ 2>/dev/null || true
    T0=\$(date +%s)
    { echo $WEATHER /tmp/om2-emulator/coupler_weather_all_v1.pt
      for y in \$(seq 1970 1995); do echo $NATIVE/train_\$y.pt /tmp/om2-native/train_\$y.pt
        echo $ICE/joint3_\$y.pt /tmp/om2-joint/joint3_\$y.pt; echo $ICE/atm_\$y.pt /tmp/om2-joint/atm_\$y.pt; done; } | xargs -P 8 -n 2 bash -c 'stage \$0 \$1'
    sync; touch /tmp/om2-joint/STAGED_TRAIN; echo \"\$(hostname) 1970-1995 staged in \$(( \$(date +%s) - T0 )) s\"
    df -h /tmp | tail -1" &
STAGE=$!
read -r N1 N2 <<< "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
SF=$CH/step.sh; J=$SLURM_JOB_ID; END=$((START + 4 * 3600))
export NANCHK=1 UPDATE_SCALE=3 RESERVE=1500 TRAIN_GPUS=7 GLOBAL_BATCH=14 W_LARGE=0 POOL_SHARE=0 TRAIN_YEARS=1970-1994 VALID_YEAR=1995
train() {   # run name, log (EXCLUDE: the other node); a run that fails is started again from its last epoch
    for try in 1 2 3 4 5 6 7 8; do
        [ -e $CH/CHECK_FAILED ] && return 0
        $SF $J train $1 >> $2 2>&1 || true
        grep -qE "out of time after epoch|^STOP after" $2 && return 0
        [ $((END - $(date +%s))) -lt 3600 ] && return 0
        echo "$(date): $1 ended early (try $try): starting it again"; sleep 20
    done
}
# the rebuilt corner files for 1970-1995 (26 years x 6 kinds), arriving from Spartan: wait until all are there and
# none is still being written (rsync's temporary files start with a dot)
U=/scratch/pawsey0364/txs156/OM2-emulator
have() { for y in $(seq 1970 1995); do for f in $U/native/ugrid/{trainu,eta,rest_heat_v4,rest_tau_u,fast}_$y.pt $U/ice/ugrid/joint3u_$y.pt; do [ -e $f ] && echo; done; done | wc -l; [ -e $U/native/ugrid/vel_1970.pt ] || echo missing-vel; }
until [ "$(have)" = 156 ] && [ -e $U/native/ugrid/vel_1970.pt ] && ! ls -a $U/native/ugrid $U/ice/ugrid | grep -qE '^\..*\.pt\.'; do echo "$(date): $(have) of 156 corner files: waiting"; sleep 120; done
echo "$(date): all 156 corner files there"
mkdir -p $NATIVE/joint_v16e_oor $NATIVE/joint_v16e_base
lfs setstripe -c 3 -o 46,47,48 $NATIVE/joint_v16e_base 2>/dev/null || true
# 2026-12-23 (the user): one run on both nodes, 7 GPUs each (batch 14 = 1 sample per GPU), the 8th GPUs for checks
( export OOR_SHARE=0.25; train joint_v16e_oor $NATIVE/logs/step_v16e_oor_$J.log ) & A=$!
# the compiled-step checks, once per code version (CHECKED_OK holds the passing job), on each node's 8th GPU
if [ ! -e $CH/CHECKED_OK ]; then
    until srun --jobid=$J --overlap --network=no_vni -N 2 --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/STAGED_TRAIN ]" 2>/dev/null; do sleep 30; done
    ( cd $CH; bash check.sh $J $N1 7 joint_v16e gcmp "0.00390625 0.00390625" ) & C1=$!
    ( cd $CH; bash check.sh $J $N2 7 joint_v16e gcmpg "0.00390625 0.00390625" ) & C2=$!
    wait $C1 || true; wait $C2 || true
    L=$NATIVE/logs; OK=1
    [ "$(grep -c 'finite True' $L/gcmpg_joint_v16e.log || true)" = 2 ] || OK=0
    # step 3's largest differences: tracers (heat salt SST SSS) <= 0.01 and eta <= 0.05, as every passing version on MI250X
    # (v15f-v16c: tracers <= 0.0071, eta 0.014-0.023, u/v 0.03-0.07); u/v <= 1 (the 2026-12-23 first-step bug gave 3.5-10)
    D=$(grep -E '^GCMP step 3: ' $L/gcmp_joint_v16e.log | head -1 || true)
    for nl in heat:0.01 salt:0.01 SST:0.01 SSS:0.01 eta:0.05 u:1 v:1; do n=${nl%%:*}; lim=${nl##*:}
        x=$(echo "$D" | grep -oE "(^|; |: )$n rms eager [0-9.]+ compiled [0-9.]+ largest difference [0-9.e+-]+" | awk '{print $NF}' || true)
        [ -n "$x" ] && awk -v d=$x -v l=$lim 'BEGIN { exit !(d <= l) }' || { OK=0; echo "check: $n step-3 difference ${x:-missing} > $lim"; }
    done
    if [ $OK = 1 ]; then echo $J > $CH/CHECKED_OK; echo "$(date): compiled checks PASSED ($D; gradients finite)"
    else touch $CH/CHECK_FAILED $CH/STOP_CHAIN_S; echo "$(date): compiled checks FAILED (see gcmp/gcmpg_joint_v16e.log): stopping the training"
        touch $NATIVE/joint_v16e_oor/STOP; echo "$(date): training stopped (STOP), the allocation kept for a swap (research/swap/$J.env, then end the step)"; fi   # HOUSE RULE: never cancel a job
fi
wait $A || true
echo "$(date): training ended"; kill $STAGE 2>/dev/null || true

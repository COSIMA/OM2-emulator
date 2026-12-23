#!/bin/bash
# A 16-node allocation held for 24 h, for training / evaluation attempts as job steps (step.sh): a step can be
# cancelled and rerun at once, no queue, and the data staged here (1970-2018, the weather cache, the MIOpen cache) stay
# on every node's NVMe for every step. Steps are launched by this script itself (not from a login node, whose
# processes may die overnight): it runs each command file dropped in native/holder_cmd/n<nodes>/ (e.g. a line
# "./step.sh $SLURM_JOB_ID train joint_full"), in the background, logging to native/logs/step_<name>_<jobid>.log.
#   sbatch holder.slurm;  echo './step.sh $SLURM_JOB_ID train joint_fold' > native/holder_cmd/n16/train.cmd
#SBATCH --job-name=om2-v14twin
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=04:00:00
#SBATCH --exclude=nid002984
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v14twin_%j.log
set -euo pipefail
NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native
ICE=/scratch/pawsey0364/txs156/OM2-emulator/ice
WEATHER=/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt
START=$(date +%s)
# The next job, queued by this one to start when it ends (2026-12-21: Pawsey asked for no polling loops on the login
# nodes; this replaces the chain scripts). STOP_CHAIN in the code folder ends the chain; so does a job that starts under
# 30 min after the one before it (jobs that fail at once would otherwise resubmit for ever)
CH=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15g
LAST=$(cat $CH/CHAIN_LAST_START 2>/dev/null || echo 0); echo $START > $CH/CHAIN_LAST_START; echo $SLURM_JOB_ID > $CH/CHAIN_CURRENT
if [ ! -e $CH/STOP_CHAIN ] && [ $((START - LAST)) -gt 1800 ]; then
    NEXT=$( unset ${!SLURM_@}; sbatch --parsable --dependency=afterany:$(cat $CH/CHAIN_CURRENT) $CH/holder_v14twin.slurm ) && echo "$(date): next job $NEXT queued after this one" || echo "$(date): COULD NOT queue the next job"
else echo "$(date): chain ends here (STOP_CHAIN, or the job before started under 30 min ago)"; fi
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
# the twin runs (both: CRPS + wavelet loss, the river-mouth mixing; one with the large-error loss, one without) start from
# random weights, the same for both, or go on from their checkpoints, a node each. A run that fails is
# started again from its last epoch; the job stays until both have ended. Free runs start only after both trainings have
# ended: one beside a training run filled its GPU and ended both (2026-12-17).
read -r N1 N2 <<< "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
SF=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15g/step.sh; S=$SF; J=$SLURM_JOB_ID; END=$((START + 4 * 3600))
export NANCHK=1 GLOBAL_BATCH=16 UPDATE_SCALE=3 RESERVE=1500
train() {   # run name, -, log (EXCLUDE: the other node)
    for try in 1 2 3 4 5 6 7 8; do
        $S $J train $1 >> $3 2>&1 || true
        grep -qE "out of time after epoch|^STOP after" $3 && return 0
        [ $((END - $(date +%s))) -lt 3600 ] && return 0
        echo "$(date): $1 ended early (try $try): starting it again"; sleep 20
    done
}
W=$(cat $NATIVE/v7_w_large)      # the large-error loss's weight (pull_large.py)
# both: the physical column bounds, the large-error loss, 7 GPUs a node training (batch 14); one with the drifted pool,
# its free runs on its node's 8th GPU (step.sh pool), one without
export W_LARGE=$W TRAIN_GPUS=7 GLOBAL_BATCH=14
# v11e full (the large-error loss and the drifted pool) against v11e bare (neither: CRPS + wavelet only); both with the
# column frazil floor and the shallow-column link (2026-12-18)
# v14 (2026-12-21): v12 + MOM5 barotropic step (baro.py) + MOM5 sea-level smoothing; both runs go on from v12 latest epochs
# v11i (2026-12-21): both in v11i's code (10-day windows throughout); bare from v11e's epoch 12 and pool from v11g's epoch 12 (the last 10-day epochs) (its optimiser kept). v11g: both runs in v11g's code (each gradient day over its lead time's typical loss); bare from v11e's epoch 14, pool from v11f's epoch 11
mkdir -p $NATIVE/joint_v14_pool $NATIVE/joint_v14_bare
# first job: from v12's latest epochs (seed.sh), the best score and patience afresh (reseed.py)
if [ ! -e $NATIVE/joint_v14_bare/checkpoint.pt ]; then
    $CH/seed.sh && ( module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
      srun --overlap --network=no_vni -N1 -n1 -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python $CH/reseed.py" )
fi
( export EXCLUDE=$N2 POOL_SHARE=0.25 W_LARGE=0; S=$SF; train joint_v14_pool - $NATIVE/logs/step_v14pool_$J.log ) & A=$!
( export EXCLUDE=$N1 POOL_SHARE=0 W_LARGE=0; train joint_v14_bare - $NATIVE/logs/step_v14bare_$J.log ) & B=$!
( export POOL_NODE=$N1 POOL_MEM=40G      # its own host memory: launched after the training, it got ~10 GB and was killed
  while [ $((END - $(date +%s))) -gt 2400 ]; do ${SF%step.sh}step_pool.sh $J pool joint_v14_pool >> $NATIVE/logs/step_v14poolrun_$J.log 2>&1; sleep 30; done ) & P=$!
wait $A || true; wait $B || true
echo "$(date): both trainings ended"; kill $P 2>/dev/null || true; pkill -f "step_pool.sh $J pool" || true
# each run's latest epoch
P=29541; F=()
for t in v14_pool:$N1:$SF v14_bare:$N2:$S; do
    IFS=: read n node scr <<< "$t"; E=$(ls $NATIVE/joint_$n/snapshots | sort | tail -1); K=$(echo $E | tr -dc 0-9); echo "free runs of $n from $E"
    D=joint_${n}_free_$K; mkdir -p $NATIVE/$D; cp $NATIVE/joint_$n/snapshots/$E $NATIVE/$D/best.pt
    ( export EVAL_NODE=$node MASTER_PORT=$P; $scr $J eval $D > $NATIVE/logs/step_${n}_free_${K}_$J.log 2>&1 ) & F+=($!); P=$((P + 1))
done
wait "${F[@]}" || true
echo "$(date): all ended"; kill $STAGE 2>/dev/null || true

#!/bin/bash
# the v11h pool training as a step of a running v11g twin job (2026-12-21), with the holder's settings and retry rule
J=${1:?job}; NATIVE=/scratch/pawsey0364/txs156/OM2-emulator/native; S=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11h/step.sh
L=$NATIVE/logs/step_v11hpool_$J.log
END=$(date -d "$(SLURM_TIME_FORMAT=standard squeue -j $J -h -o %e)" +%s)
read -r N1 N2 <<< "$(scontrol show hostnames "$(squeue -j $J -h -o %N)" | tr '\n' ' ')"
export NANCHK=1 UPDATE_SCALE=3 RESERVE=1500 TRAIN_GPUS=7 GLOBAL_BATCH=14 EXCLUDE=$N2 POOL_SHARE=0.25 W_LARGE=0
for try in 1 2 3 4 5 6 7 8; do
    $S $J train joint_v11g_pool >> $L 2>&1 || true
    grep -qE "out of time after epoch|^STOP after" $L && exit 0
    [ $((END - $(date +%s))) -lt 3600 ] && exit 0
    echo "$(date): ended early (try $try): starting it again" >> $L; sleep 20
done

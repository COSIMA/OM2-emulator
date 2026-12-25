#!/bin/bash
# v20a (2026-12-24): after the v19i check job has finished, the v20a compiled-step checks and the smoke test on GPU 7 of
# the running training job's two nodes (no swap)
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
unset ${!SLURM_@}
O=/scratch/pawsey0364/txs156/OM2-emulator; cd $O/research/joint_v20a; L=$O/native/logs; V=$L/v19i_check_55696533.log
until grep -qE "ending training step|NOT swapped" $V 2>/dev/null; do sleep 60; done
sleep 120
J=$(squeue -u txs156 -h -n om2-v16e-s -t RUNNING -o %i | head -1); echo "$(date): training job $J"
N=$(scontrol show hostnames $(squeue -j $J -h -o %N)); N1=$(echo "$N" | head -1); N2=$(echo "$N" | tail -1)
until srun --jobid=$J --overlap --network=no_vni -N 2 --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/STAGED_TRAIN ]" 2>/dev/null; do sleep 60; done
( bash check.sh $J $N1 7 joint_v20a gcmp "0.00390625 0.00390625"; bash check.sh $J $N1 7 joint_v20a smoke_v20a "0.00390625 0.00390625" ) > /dev/null 2>&1 &
bash check.sh $J $N2 7 joint_v20a gcmpg "0.00390625 0.00390625" > /dev/null 2>&1 &
wait
echo "$(date): done"; grep -E "GCMP step 3:" $L/gcmp_joint_v20a.log | cut -c1-500; grep -E "GCMPG gradient" $L/gcmpg_joint_v20a.log; grep SMOKE $L/smoke_v20a_joint_v20a.log
grep -iE "error|Traceback" $L/gcmp_joint_v20a.log $L/gcmpg_joint_v20a.log $L/smoke_v20a_joint_v20a.log | head -5

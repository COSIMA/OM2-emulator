#!/bin/bash
# v20 full (2026-12-24, the user: "an attempt at a full replacement"): after v20a's check job (55696827) is done and its
# swap job (55702182) has swapped or not, the v20b compiled-step checks and smoke test on GPU 7 of the running training
# job's two nodes; if they pass, the training swapped to v20b fresh (as v20a's swap_when_checked.sh). A CPU job: no login loops
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
unset ${!SLURM_@}
O=/scratch/pawsey0364/txs156/OM2-emulator; cd $O/research/joint_v20b; L=$O/native/logs
until grep -q "done" $L/v20a_check_55696827.log 2>/dev/null; do sleep 60; done
until grep -qE "ending training step|NOT swapped" $L/v20a_swap_55702182.log 2>/dev/null; do sleep 60; done
sleep 300
J=$(squeue -u txs156 -h -n om2-v16e-s -t RUNNING -o %i | head -1); echo "$(date): training job $J"
N=$(scontrol show hostnames $(squeue -j $J -h -o %N)); N1=$(echo "$N" | head -1); N2=$(echo "$N" | tail -1)
until srun --jobid=$J --overlap --network=no_vni -N 2 --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/STAGED_TRAIN ]" 2>/dev/null; do sleep 60; done
( bash check.sh $J $N1 7 joint_v20b gcmp "0.00390625 0.00390625"; bash check.sh $J $N1 7 joint_v20b smoke_v20b "0.00390625 0.00390625" ) > /dev/null 2>&1 &
bash check.sh $J $N2 7 joint_v20b gcmpg "0.00390625 0.00390625" > /dev/null 2>&1 &
wait
echo "$(date): checks done"
grep -iE "error|Traceback" $L/gcmp_joint_v20b.log $L/gcmpg_joint_v20b.log $L/smoke_v20b_joint_v20b.log | head -5
s3=$(grep -E "GCMP step 3:" $L/gcmp_joint_v20b.log)
ok=$(echo "$s3" | python3 -c "
import re,sys; t=sys.stdin.read(); d=dict(re.findall(r'(\w+) rms eager [\d.]+ compiled [\d.]+ largest difference ([\d.e+-]+)',t))
print(int(len(d)==7 and all(float(d[k])<=0.002 for k in ('heat','salt','SST','SSS')) and float(d['eta'])<=0.01 and max(float(d['u']),float(d['v']))<=0.2))")
fin=$(grep -c "finite True" $L/gcmpg_joint_v20b.log)
sm=$(python3 -c "
import re; t=open('$L/smoke_v20b_joint_v20b.log').read()
med=[float(x) for x in re.findall(r'\|dSST\| median ([\d.e+-]+)',t)]
print(int('SMOKE random-init: PASS' in t and 'SMOKE network-zero: PASS' in t and len(med)==32 and max(med)<0.1))" 2>/dev/null)
echo "$(date): v20b checks: ok=$ok finite=$fin smoke=$sm"; echo "$s3" | cut -c1-500; grep -E "GCMPG gradient" $L/gcmpg_joint_v20b.log; grep -E "SMOKE .*(step (0|15)|PASS|FAIL)" $L/smoke_v20b_joint_v20b.log | cut -c1-300
if [ "$ok" = 1 ] && [ "$fin" = 2 ] && [ "$sm" = 1 ]; then
  J=$(squeue -u txs156 -h -n om2-v16e-s -t RUNNING -o %i | head -1)
  mkdir -p $O/native/joint_v20b; lfs setstripe -c 3 -o 46,47,48 $O/native/joint_v20b
  # whatever runs now (v20a if its checks passed, else v19h) -> v20b
  sed -i -E "s/joint_v[0-9]+[a-z]*/joint_v20b/g" $O/research/swap/default.env; rm -f $O/research/swap/$J.env
  grep -E "CODE|RUNNAME" $O/research/swap/default.env
  st=$(squeue -s -j $J -h -o "%i %N" | awk '$2 ~ /,/ && $1 !~ /extern|batch/ {print $1}' | tail -1); echo "ending training step $st"; [ -n "$st" ] && scancel $st
  sleep 300; grep -E "swap file read|starting fresh" $L/step_v16e_oor_$J.log | tail -2 | cut -c1-160
else echo "NOT swapped: review the numbers by hand"; fi
echo "$(date): finished"

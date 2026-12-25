#!/bin/bash
# run inside a small CPU job that starts when the next training job ($1) starts: wait for its staging, run v19c's
# compiled-step checks on its spare GPUs, and on a pass swap the training to v19c (fresh) via the swap files
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
unset ${!SLURM_@}
O=/scratch/pawsey0364/txs156/OM2-emulator; J=$1; cd $O/research/joint_v19d; L=$O/native/logs
until srun --jobid=$J --overlap --network=no_vni -N 2 --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/STAGED_TRAIN ]" 2>/dev/null; do sleep 60; done
until grep -q "swap file read" $L/step_v16e_oor_$J.log 2>/dev/null; do sleep 60; done
N=$(scontrol show hostnames $(squeue -j $J -h -o %N)); N1=$(echo "$N" | head -1); N2=$(echo "$N" | tail -1)
bash check.sh $J $N1 7 joint_v19d gcmp "0.00390625 0.00390625" > /dev/null 2>&1 & bash check.sh $J $N2 7 joint_v19d gcmpg "0.00390625 0.00390625" > /dev/null 2>&1 & wait
s3=$(grep -E "GCMP step 3:" $L/gcmp_joint_v19d.log)
ok=$(echo "$s3" | python3 -c "
import re,sys; t=sys.stdin.read(); d=dict(re.findall(r'(\w+) rms eager [\d.]+ compiled [\d.]+ largest difference ([\d.e+-]+)',t))
print(int(len(d)==7 and all(float(d[k])<=0.011 for k in ('heat','salt','SST','SSS')) and float(d['eta'])<=0.05 and max(float(d['u']),float(d['v']))<=1))")
fin=$(grep -c "finite True" $L/gcmpg_joint_v19d.log)
echo "$(date): v19c checks: step3 ok=$ok finite=$fin"; echo "$s3" | cut -c1-460; grep -E "GCMPG gradient" $L/gcmpg_joint_v19d.log
if [ "$ok" = 1 ] && [ "$fin" = 2 ]; then
  mkdir -p $O/native/joint_v19d; lfs setstripe -c 3 -o 46,47,48 $O/native/joint_v19d
  sed -i 's/joint_v18f/joint_v19d/g' $O/research/swap/default.env; sed 's/joint_v18f/joint_v19d/g' $O/research/swap/default.env > $O/research/swap/$J.env
  st=$(squeue -s -j $J -h -o "%i %N" | awk '$2 ~ /,/ && $1 !~ /extern|batch/ {print $1}' | tail -1); echo "ending training step $st"; [ -n "$st" ] && scancel $st
  sleep 180; grep -E "swap file read|starting fresh" $L/step_v16e_oor_$J.log | tail -2 | cut -c1-160
else echo "NOT swapped (v18f continues)"; fi

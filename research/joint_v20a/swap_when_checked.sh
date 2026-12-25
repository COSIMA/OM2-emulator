#!/bin/bash
# 2026-12-24 (the user: "move straight to training and testing v20"): once v20a's checks (check_v20a.sh) are done and
# pass, swap the running training to v20a fresh. Pass in physical terms: the forward check's differences are in v20a's
# fixed scales (~20x coarser than v19's), so tracers <= 0.002, eta <= 0.01, u/v <= 0.2 (~5x tighter than v19's marks); gradients finite twice
O=/scratch/pawsey0364/txs156/OM2-emulator; L=$O/native/logs; C=$(ls -t $L/v20a_check_*.log | head -1)
until grep -q "done" $C 2>/dev/null; do sleep 60; done
s3=$(grep -E "GCMP step 3:" $L/gcmp_joint_v20a.log)
ok=$(echo "$s3" | python3 -c "
import re,sys; t=sys.stdin.read(); d=dict(re.findall(r'(\w+) rms eager [\d.]+ compiled [\d.]+ largest difference ([\d.e+-]+)',t))
print(int(len(d)==7 and all(float(d[k])<=0.002 for k in ('heat','salt','SST','SSS')) and float(d['eta'])<=0.01 and max(float(d['u']),float(d['v']))<=0.2))")
fin=$(grep -c "finite True" $L/gcmpg_joint_v20a.log)
echo "$(date): v20a checks: ok=$ok finite=$fin"; echo "$s3" | cut -c1-500; grep -E "GCMPG gradient" $L/gcmpg_joint_v20a.log
if [ "$ok" = 1 ] && [ "$fin" = 2 ]; then
  J=$(squeue -u txs156 -h -n om2-v16e-s -t RUNNING -o %i | head -1)
  mkdir -p $O/native/joint_v20a; lfs setstripe -c 3 -o 46,47,48 $O/native/joint_v20a
  sed -i -E "s/joint_v19[a-z]/joint_v20a/g" $O/research/swap/default.env; rm -f $O/research/swap/$J.env
  st=$(squeue -s -j $J -h -o "%i %N" | awk '$2 ~ /,/ && $1 !~ /extern|batch/ {print $1}' | tail -1); echo "ending training step $st"; [ -n "$st" ] && scancel $st
  sleep 240; grep -E "swap file read|starting fresh" $L/step_v16e_oor_$J.log | tail -2 | cut -c1-160
else echo "NOT swapped: review the numbers by hand"; fi

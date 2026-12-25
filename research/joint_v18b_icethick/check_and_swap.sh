#!/bin/bash
# compiled-step checks for v18b on the job's spare GPUs; if they pass, swap the training to v18b (fresh) via the swap files
O=/scratch/pawsey0364/txs156/OM2-emulator; J=$1; cd $O/research/joint_v18b_icethick; L=$O/native/logs
bash check.sh $J nid002088 7 joint_v18b_icethick gcmp "0.00390625 0.00390625" > /dev/null 2>&1 & bash check.sh $J nid002184 7 joint_v18b_icethick gcmpg "0.00390625 0.00390625" > /dev/null 2>&1 & wait
s3=$(grep -E "GCMP step 3:" $L/gcmp_joint_v18b_icethick.log)
ok=$(echo "$s3" | python3 -c "
import re,sys; t=sys.stdin.read(); d=dict(re.findall(r'(\w+) rms eager [\d.]+ compiled [\d.]+ largest difference ([\d.e+-]+)',t))
print(int(len(d)==7 and all(float(d[k])<=0.01 for k in ('heat','salt','SST','SSS')) and float(d['eta'])<=0.05 and max(float(d['u']),float(d['v']))<=1))")
fin=$(grep -c "finite True" $L/gcmpg_joint_v18b_icethick.log)
echo "$(date): v18b checks: step3 ok=$ok finite=$fin"; echo "$s3" | cut -c1-400
if [ "$ok" = 1 ] && [ "$fin" = 2 ]; then
  mkdir -p $O/native/joint_v18b_icethick; lfs setstripe -c 3 -o 46,47,48 $O/native/joint_v18b_icethick
  for j in 55629837 55641644 55627762; do printf 'CODE=%s/research/joint_v18b_icethick\nRUNNAME=joint_v18b_icethick\n' $O > $O/research/swap/$j.env; done
  st=$(squeue -s -j $J -h -o "%i %N" | awk '$2 ~ /,/ && $1 !~ /extern|batch/ {print $1}' | tail -1)
  echo "ending training step $st"; [ -n "$st" ] && scancel $st
  sleep 150; grep -E "swap file read" $L/step_v16e_oor_$J.log | tail -1 | cut -c1-200; grep -E "starting fresh" $L/step_v16e_oor_$J.log | tail -1
else echo "NOT swapped"; fi

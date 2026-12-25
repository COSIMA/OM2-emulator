#!/bin/bash
# v18c's compiled-step checks on job $1's spare GPUs (after staging); if they fail, swap the training back to v18 (resume)
O=/scratch/pawsey0364/txs156/OM2-emulator; J=$1; cd $O/research/joint_v18d_icethick; L=$O/native/logs
until srun --jobid=$J --overlap --network=no_vni -N 2 --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/STAGED_TRAIN ]" 2>/dev/null; do sleep 30; done
N1=$(scontrol show hostnames $(squeue -j $J -h -o %N) | head -1); N2=$(scontrol show hostnames $(squeue -j $J -h -o %N) | tail -1)
bash check.sh $J $N1 7 joint_v18d_icethick gcmp "0.00390625 0.00390625" > /dev/null 2>&1 & bash check.sh $J $N2 7 joint_v18d_icethick gcmpg "0.00390625 0.00390625" > /dev/null 2>&1 & wait
s3=$(grep -E "GCMP step 3:" $L/gcmp_joint_v18d_icethick.log)
ok=$(echo "$s3" | python3 -c "
import re,sys; t=sys.stdin.read(); d=dict(re.findall(r'(\w+) rms eager [\d.]+ compiled [\d.]+ largest difference ([\d.e+-]+)',t))
print(int(len(d)==7 and all(float(d[k])<=0.01 for k in ('heat','salt','SST','SSS')) and float(d['eta'])<=0.05 and max(float(d['u']),float(d['v']))<=1))")
fin=$(grep -c "finite True" $L/gcmpg_joint_v18d_icethick.log)
echo "$(date): v18c checks: step3 ok=$ok finite=$fin"; echo "$s3" | cut -c1-420; grep -E "GCMPG gradient" $L/gcmpg_joint_v18d_icethick.log
if [ "$ok" = 1 ] && [ "$fin" = 2 ]; then echo PASSED; touch CHECKED_OK; else
  echo "FAILED: back to v18"; for j in $J 55651886 55627762; do sed -i "s/joint_v18d_icethick/joint_v18_icethick/g" $O/research/swap/$j.env; done
  st=$(squeue -s -j $J -h -o "%i %N" | awk '$2 ~ /,/ && $1 !~ /extern|batch/ {print $1}' | tail -1); [ -n "$st" ] && scancel $st; fi

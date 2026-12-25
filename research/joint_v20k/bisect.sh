#!/bin/bash
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
unset ${!SLURM_@}
O=/scratch/pawsey0364/txs156/OM2-emulator; cd $O/research/joint_v20k; L=$O/native/logs
J=$(squeue -u txs156 -h -n om2-v16e-s -t RUNNING -o %i | head -1)
N=$(scontrol show hostnames $(squeue -j $J -h -o %N)); N1=$(echo "$N" | head -1); N2=$(echo "$N" | tail -1)
bash check.sh $J $N1 7 joint_v20k_t gcmp "0.00390625 0.00390625" > /dev/null 2>&1 &
bash check.sh $J $N2 7 joint_v20k_e gcmp "0.00390625 0.00390625" > /dev/null 2>&1 &
wait; for x in t e; do echo "== $x"; grep "GCMP step 3" $L/gcmp_joint_v20k_$x.log | cut -c1-700; done

#!/bin/bash
# pause_free_now.sh JOB NODE_NEW NODE_OLD: stops both twin trainings at once (they go on from their last saved epoch afterwards); each loss free-runs on its own node, 15 min at most
J=$1; R=/scratch/pawsey0364/txs156/OM2-emulator; cd $R/native; declare -A N=([wavelet]=$2 [oldloss]=$3); PAT="^[^ ]*python[^ ]* -u full.py"
on() { timeout 60 srun --jobid=$J --overlap --network=no_vni -w $1 -N1 -n1 -c1 "${@:2}"; }
touch joint_v6_wavelet/PAUSE joint_v6_oldloss/PAUSE; trap 'rm -f joint_v6_wavelet/PAUSE joint_v6_oldloss/PAUSE' EXIT
for s in $(squeue -s -h -j $J -o %i | grep -E "\.[0-9]+$"); do scancel $s; done
for n in wavelet oldloss; do until [ "$(on ${N[$n]} bash -c "pgrep -u $USER -f '$PAT' | wc -l" 2>/dev/null)" = 0 ]; do sleep 3; done; done
K=$(comm -12 <(ls joint_v6_wavelet/snapshots) <(ls joint_v6_oldloss/snapshots) | tail -1 | tr -dc 0-9); date; echo "both stopped; free runs from epoch $K"; P=29531
for n in wavelet oldloss; do
    D=joint_v6_${n}_free_$K; mkdir -p $D; cp joint_v6_$n/snapshots/epoch_$K.pt $D/best.pt
    NANCHK=1 MASTER_PORT=$P EVAL_NODE=${N[$n]} $R/research/joint_v6/step.sh $J eval $D > logs/step_v6_free_${n}_${K}_$J.log 2>&1 & P=$((P + 1))
done
for k in $(seq 180); do [ -z "$(jobs -r)" ] && break; sleep 5; done
if [ -n "$(jobs -r)" ]; then echo "15 min: stopping the free runs"; for n in wavelet oldloss; do on ${N[$n]} pkill -u $USER -f "$PAT"; done; sleep 10; fi
rm -f joint_v6_wavelet/PAUSE joint_v6_oldloss/PAUSE; date; echo "training goes on"
for n in wavelet oldloss; do echo "== $n"; grep -E "^FREE|Traceback|out of memory" logs/step_v6_free_${n}_${K}_$J.log | cut -c1-420; done

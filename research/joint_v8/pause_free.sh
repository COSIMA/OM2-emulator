#!/bin/bash
# pause_free.sh JOB NODE: the new-loss run stops at the end of its epoch, both losses free-run on its node (15 min at most), it goes on
J=$1; N=$2; R=/scratch/pawsey0364/txs156/OM2-emulator; cd $R/native; W=logs/step_v6wavelet_$J.log; D0=joint_v6_wavelet
touch $D0/PAUSE $D0/HANDOFF; trap 'rm -f joint_v6_wavelet/PAUSE joint_v6_wavelet/HANDOFF' EXIT
until grep -q "^HANDOFF after epoch" $W; do [ -z "$(squeue -h -j $J -o %T)" ] && { echo "job ended"; exit 1; }; sleep 5; done
# its GPUs empty, not just its last line printed
until ! timeout 60 srun --jobid=$J --overlap --network=no_vni -w $N -N1 -n1 -c1 pgrep -u $USER -f "^[^ ]*python[^ ]* -u full.py" > /dev/null 2>&1; do sleep 5; done
sleep 10; rm -f $D0/HANDOFF; date; grep "^HANDOFF" $W
K=$(comm -12 <(ls joint_v6_wavelet/snapshots) <(ls joint_v6_oldloss/snapshots) | tail -1 | tr -dc 0-9); echo "free runs from epoch $K"; P=29621
for n in wavelet oldloss; do
    D=joint_v6_${n}_free_$K; mkdir -p $D; cp joint_v6_$n/snapshots/epoch_$K.pt $D/best.pt
    NANCHK=1 ABLATE=1 MASTER_PORT=$P EVAL_NODE=$N $R/research/joint_v6/step.sh $J eval $D > logs/step_v6_free_${n}_${K}_$J.log 2>&1 & P=$((P + 1))
done
for k in $(seq 180); do [ -z "$(jobs -r)" ] && break; sleep 5; done
if [ -n "$(jobs -r)" ]; then echo "15 min: stopping the free runs"; timeout 60 srun --jobid=$J --overlap --network=no_vni -w $N -N1 -n1 -c1 pkill -u $USER -f "^[^ ]*python[^ ]* -u full.py"; sleep 10; fi
rm -f $D0/PAUSE; date; echo "training goes on"
for n in wavelet oldloss; do echo "== $n"; grep -E "^FREE|Traceback|out of memory" logs/step_v6_free_${n}_${K}_$J.log | cut -c1-420; done

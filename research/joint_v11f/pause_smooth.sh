#!/bin/bash
# pause_smooth.sh JOB NODE: the new-loss run stops at the end of its epoch; on its node both losses' epoch 16 free runs go on from before
# their blow-up with the hot spot that ended each smoothed (full.hotspot_smoother), 20 min at most; then training goes on
J=$1; N=$2; R=/scratch/pawsey0364/txs156/OM2-emulator; cd $R/native; W=logs/step_v6wavelet_$J.log; D0=joint_v6_wavelet; PAT="^[^ ]*python[^ ]* -u full.py"
on() { timeout 60 srun --jobid=$J --overlap --network=no_vni -w $N -N1 -n1 -c1 "$@"; }
NSI=70,79,125,160; KARA=68,80,55,105        # New Siberian Islands; Kara Sea (degrees)
touch $D0/PAUSE $D0/HANDOFF; trap 'rm -f joint_v6_wavelet/PAUSE joint_v6_wavelet/HANDOFF' EXIT
until grep -q "^HANDOFF after epoch" $W; do [ -z "$(squeue -h -j $J -o %T)" ] && { echo "job ended"; exit 1; }; sleep 5; done
until [ "$(on bash -c "pgrep -u $USER -f '$PAT' | wc -l" 2>/dev/null)" = 0 ]; do sleep 3; done
rm -f $D0/HANDOFF; date; grep "^HANDOFF" $W
go() {   # loss, port, test day, test box, control day, control box
    local A=joint_v6_$1_free_016 D=joint_v6_$1_smooth_016; mkdir -p $D; cp $A/best.pt $A/state_test_$3.pt $A/state_control_$5.pt $D/
    NANCHK=1 ABLATE=1 MASTER_PORT=$2 EVAL_NODE=$N FREE_FROM_TEST=$3 SMOOTH_TEST=$4 FREE_FROM_CONTROL=$5 SMOOTH_CONTROL=$6 \
        $R/research/joint_v6/step.sh $J eval $D > logs/step_v6_smooth_$1_016_$J.log 2>&1 &
}
go wavelet 29621 120 $NSI 60 $KARA
go oldloss 29622 240 $KARA 120 $KARA
for k in $(seq 240); do [ -z "$(jobs -r)" ] && break; sleep 5; done
if [ -n "$(jobs -r)" ]; then echo "20 min: stopping the free runs"; on pkill -u $USER -f "$PAT"; sleep 10; fi
rm -f $D0/PAUSE; date; echo "training goes on"
for n in wavelet oldloss; do echo "== $n"; grep -E "^FREE|^SMOOTHING|Traceback|Error|out of memory" logs/step_v6_smooth_${n}_016_$J.log | grep -v amdsmi | cut -c1-420; done

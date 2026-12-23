#!/bin/bash
# standing watcher on the v10 twin (2026-12-18): every 3 min, the chain's current job's logs; exits (so the session is
# told) on the first sign of trouble, printing it: a NaN training loss or gradient, or dead weights (loss 0, gradient 0;
# an update's 'ocean nan' alone is one window that ran away, its loss still finite: normal), gradient size > 50 in 3+ of the
# last 20 updates, a Traceback/OOM, a training run that ended early, pool runs of under 3 days, or no new log line in 20 min
D=/scratch/pawsey0364/txs156/OM2-emulator; N=$D/native; seen_valid=""
J0=$(cat $D/research/joint_v11g/CHAIN_CURRENT); early=$(grep -c "ended early" $N/logs/v11gtwin_$J0.log 2>/dev/null); early=${early:-0}   # the ones before it started: known
while true; do
  J=$(cat $D/research/joint_v11g/CHAIN_CURRENT); [ "$J" != "$J0" ] && { J0=$J; early=0; }
  # the job itself: gone from the queue without the chain moving on, or FAILED
  st=$(sacct -j $J -X -n -o State 2>/dev/null | head -1 | xargs); case "$st" in FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_ME*) echo "ALERT job $J $st"; exit 1;; esac
  for r in ${WATCH:-pool bare}; do      # a run that should be training but has written nothing for 45 min (a start that never came)
    L=$N/logs/step_$( [ $r = pool ] && echo v11gpool || echo v11gbare )_$J.log
    if [ -f $L ] && ! grep -qE "^epoch [0-9]+ update" $L && [ $(( $(date +%s) - $(date -d "$(sacct -j $J -X -n -o Start | head -1)" +%s) )) -gt 2700 ]; then echo "ALERT $r ($J): no training update 45 min into the job"; exit 1; fi
  done
  for r in ${WATCH:-pool bare}; do
    L=$N/logs/step_$( [ $r = pool ] && echo v11gpool || echo v11gbare )_$J.log; [ -f $L ] || continue
    U=$(grep -E "^epoch [0-9]+ update" $L | tail -20)
    [ -n "$U" ] && echo "$U" | tail -1 | grep -qE "loss nan|gn nan|loss 0.0000 .* gn 0.00" && { echo "ALERT $r ($J): NaN in training: $(echo "$U" | tail -1)"; exit 1; }
    n=$(echo "$U" | awk '{for(i=1;i<=NF;i++) if($i=="gn" && $(i+1)+0>50) c++} END{print c+0}')
    [ "$n" -ge 3 ] && { echo "ALERT $r ($J): gradient size > 50 in $n of the last 20 updates: $(echo "$U" | tail -1)"; exit 1; }
    # v11c (2026-12-20): v11b's gradient crept from ~1 to ~20 over epochs 14-17 unseen: the mean of the last 20 over 3
    m=$(echo "$U" | awk '{for(i=1;i<=NF;i++) if($i=="gn"){s+=$(i+1);c++}} END{printf "%.1f", (c>=20 ? s/c : 0)}')
    awk "BEGIN{exit !($m > 3)}" && { echo "ALERT $r ($J): mean gradient size $m over the last 20 updates (v10: ~1)"; exit 1; }
    # a new Traceback / OOM only: those already in the log when the watcher started (or last alerted) are known (2026-12-20)
    k=$(grep -cE "Traceback|OutOfMemory|out of memory" $L); kv=tb_${r}_$J; [ -z "${!kv:-}" ] && { [ -n "${FRESH:-}" ] && declare $kv=0 || declare $kv=$k; }
    [ "$k" -gt "${!kv}" ] && { echo "ALERT $r ($J): $(grep -E 'Traceback|OutOfMemory|out of memory' $L | tail -1)"; exit 1; }
    age=$(( $(date +%s) - $(stat -c %Y $L) )); [ $age -gt 1200 ] && squeue -j $J -h | grep -q RUNNING && ! grep -q "free runs of" $N/logs/v11gtwin_$J.log && { echo "ALERT $r ($J): no log line for $((age/60)) min"; exit 1; }
    v=$(grep -E "^VALID" $L | tail -1); [ -n "$v" ] && [[ "$seen_valid" != *"$r:$v"* ]] && seen_valid="$seen_valid|$r:$v" && echo "$(date +%H:%M) $r $v" | cut -c1-140
  done
  grep -q "ended early" $N/logs/v11gtwin_$J.log 2>/dev/null && [ "$(grep -c 'ended early' $N/logs/v11gtwin_$J.log)" -gt "$early" ] && { early=$(grep -c 'ended early' $N/logs/v11gtwin_$J.log); echo "ALERT ($J): $(grep 'ended early' $N/logs/v11gtwin_$J.log | tail -1)"; exit 1; }
  P=$N/logs/step_v11gpoolrun_$J.log; [[ "${WATCH:-pool}" == *pool* ]] || P=/nonexistent
  [ -f $P ] && [ "$(grep 'POOL run' $P | tail -5 | grep -cE ': [0-2] days')" -ge 5 ] && { echo "ALERT pool runner ($J): last 5 runs under 3 days: $(grep 'POOL run' $P | tail -1)"; exit 1; }
  sleep 180
done

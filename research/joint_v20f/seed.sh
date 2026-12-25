#!/bin/bash
# v14's run folders from v12's latest epochs: whole checkpoint (optimiser kept), snapshots, the pool's states as hard links
N=/scratch/pawsey0364/txs156/OM2-emulator/native; set -e
for r in pool bare; do A=$N/joint_v12_$r; B=$N/joint_v14_$r; [ -e $B/checkpoint.pt ] && { echo "$B already there"; exit 1; }
  mkdir -p $B; cp -rp $A/{checkpoint.pt,best.pt,epochs.csv,W_LARGE,snapshots,optstate} $B/; cp -rlp $A/pool $B/; echo "v14 $r: from v12 $r, $(ls $A/snapshots | tail -1), 2026-12-21; v12 + MOM5's barotropic step + sea-level smoothing" > $B/NOTE.txt; cat $B/NOTE.txt; done

#!/bin/bash
# the ugrid files training reads straight from /scratch (made 2026-12-16, after the Mediaflux backup): moved onto targets 46-48
cd /scratch/pawsey0364/txs156/OM2-emulator
mv1() { t0=$(date +%s); if lfs migrate -c 3 -o 46,47,48 $1; then echo "$(date +%T) migrated $1 $(( $(stat -c %s $1) / 1000000 / ($(date +%s) - t0 + 1) )) MB/s"; else echo "$(date +%T) FAIL $1"; fi; }
export -f mv1
for y in $(seq 1970 2004); do for p in native/ugrid/eta_ native/ugrid/trainu_ native/ugrid/rest_heat_v4_ native/ugrid/rest_tau_u_ ice/ugrid/joint3u_; do echo $p$y.pt; done; done | xargs -P ${PAR:-16} -I{} bash -c 'mv1 {}'
echo "$(date +%T) DONE"

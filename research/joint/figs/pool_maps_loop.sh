#!/bin/bash
# each new epoch of joint_v9_pool: the run of each epoch's weights that blew up soonest after a saved state copied out of
# the pool (which deletes its oldest), and the maps of the last 8 epochs remade (pool_epoch_maps.py, on the debug partition)
R=/scratch/pawsey0364/txs156/OM2-emulator; N=$R/native; seen=""
while squeue -j 55238876 -h | grep -q .; do
  now=$(ls $N/joint_v9_pool/snapshots | sort | tail -1)
  if [ "$now" != "$seen" ]; then
    sleep 600      # the new weights' first pool runs
    python3 - <<'P'
import os, re, shutil, glob
N = "/scratch/pawsey0364/txs156/OM2-emulator/native"
runs = {}
for log in sorted(glob.glob(N + "/logs/step_v9poolrun*_55238876.log")):
    e = None
    for l in open(log, errors="ignore"):
        m = re.search(r"POOL weights of epoch (\d+)", l)
        if m: e = int(m.group(1))
        m = re.search(r"POOL run (\d+) from \S+ (\d+) days, ran away", l)
        if m and e is not None: runs[(e, int(m.group(1)))] = int(m.group(2))
best = {}
for f in os.listdir(N + "/joint_v9_pool/pool"):
    if not f.endswith(".pt"): continue
    d, a, e, n = f[:-3].split("_"); a, e, n = int(a[1:]), int(e[1:]), int(n)
    if (e, n) in runs and a >= 10:
        gap = runs[(e, n)] - a
        if 0 < gap and (e not in best or gap < best[e][0] or (gap == best[e][0] and a > best[e][2])): best[e] = (gap, f, a)
have = {int(f.split("_")[2][1:]): f for f in os.listdir(N + "/v9_epoch_maps")}
for e, (gap, f, a) in best.items():
    if e not in have or have[e] != f:
        if e in have: os.remove(N + "/v9_epoch_maps/" + have[e])
        shutil.copy(N + "/joint_v9_pool/pool/" + f, N + "/v9_epoch_maps/" + f); print("epoch", e, f, "gap", gap, flush=True)
P
    module load pytorch/2.13.0-rocm7.2.4
    srun -A pawsey0364 -p debug -N1 -n1 -c 16 --mem=40G -t 00:20:00 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; OMP_NUM_THREADS=16 python $R/research/joint/figs/pool_epoch_maps.py" 2>&1 | grep -vE "kfd|amdsmi|Warn"
    echo "$(date): maps remade after $now"; seen=$now
  fi
  sleep 120
done

#!/bin/bash
# each new epoch of joint_v11i_pool: the run of each epoch's weights that blew up soonest after a saved state copied out of
# the pool (which deletes its oldest), and the maps of the last 8 epochs remade (pool_epoch_maps_v11i.py, on the debug partition)
R=/scratch/pawsey0364/txs156/OM2-emulator; N=$R/native; seen=""
while [ ! -e $R/research/joint_v11i/STOP_CHAIN ]; do
  now=$(ls $N/joint_v11i_pool/snapshots | sort | tail -1)
  if [ "$now" != "$seen" ]; then
    [ -n "$seen" ] && sleep 600
    python3 - <<'P' | tee $N/logs/pool_pick_v11i.txt
import os, re, shutil, glob
N = "/scratch/pawsey0364/txs156/OM2-emulator/native"
runs = {}
for log in sorted(glob.glob(N + "/logs/step_v11ipoolrun_*.log")):
    e = None
    for l in open(log, errors="ignore"):
        m = re.search(r"POOL weights of epoch (\d+)", l)
        if m: e = int(m.group(1))
        m = re.search(r"POOL run (\d+) from \S+ (\d+) days, (?:ran away|non-finite)", l)
        if m and e is not None: runs[(e, int(m.group(1)))] = int(m.group(2))
best = {}
for f in os.listdir(N + "/joint_v11i_pool/pool"):
    if f.endswith("_pre.pt") or not f.endswith(".pt"):      # the days-before-a-blow-up states (d_a_e_n_pre): not a run's 10-day states
        continue
    if not f.endswith(".pt"): continue
    d, a, e, n = f[:-3].split("_"); a, e, n = int(a[1:]), int(e[1:]), int(n)
    if (e, n) in runs and a >= 10:
        gap = runs[(e, n)] - a
        if 0 < gap and (e not in best or gap < best[e][0] or (gap == best[e][0] and a > best[e][2])): best[e] = (gap, f, a)
have = {int(f.split("_")[2][1:]): f for f in os.listdir(N + "/v11i_epoch_maps")}
for e, (gap, f, a) in best.items():
    if e not in have or have[e] != f:
        if e in have: os.remove(N + "/v11i_epoch_maps/" + have[e])
        shutil.copy(N + "/joint_v11i_pool/pool/" + f, N + "/v11i_epoch_maps/" + f); print("epoch", e, f, "gap", gap, flush=True)
# budget traces: the latest epoch's 3 newest runs that ended, at their worst cell (the day before a NaN, else where they
# stopped), from their last saved state (<= 14 days before the end); the state copied out first (the pool deletes its oldest)
cellof = {}
for log in sorted(glob.glob(N + "/logs/step_v11ipoolrun_*.log")):
    e = None
    for l in open(log, errors="ignore"):
        m = re.search(r"POOL weights of epoch (\d+)", l)
        if m: e = int(m.group(1))
        m = re.search(r"POOL run (\d+) from \S+ (\d+) days, (.*)", l)
        if m and e is not None:
            cs = re.findall(r"cell \((\d+),(\d+)\)", m.group(3))
            if cs: cellof[(e, int(m.group(1)))] = (int(m.group(2)), cs[-1] if "non-finite" in m.group(3) else cs[0])
have_pool = os.listdir(N + "/joint_v11i_pool/pool")      # only runs of the current pool (older runs' logs name epochs it never had)
cellof = {k: v for k, v in cellof.items() if any(f.endswith(f"_e{k[0]}_{k[1]}.pt") or f.endswith(f"_e{k[0]}_{k[1]}_pre.pt") for f in have_pool)}
if cellof:
    top = max(e for e, _ in cellof); os.makedirs(N + "/v11i_budget_states", exist_ok=True)
    for (e, n), (days, (j, i)) in sorted([kv for kv in cellof.items() if kv[0][0] == top], key=lambda kv: -kv[0][1])[:3]:
        fs = [(int(f.split("_")[1][1:]), f) for f in os.listdir(N + "/joint_v11i_pool/pool") if f.endswith(f"_e{e}_{n}.pt") or f.endswith(f"_e{e}_{n}_pre.pt")]   # the days before the blow-up first, where kept
        fs = [(a, f) for a, f in fs if 0 < days - a <= 14]
        if fs:
            a, f = max(fs); shutil.copy(N + "/joint_v11i_pool/pool/" + f, N + "/v11i_budget_states/" + f)
            print(f"BUDGET {N}/v11i_budget_states/{f} {j}:{i} {days - a + 1} {e}", flush=True)
P
    module load pytorch/2.13.0-rocm7.2.4
    srun -A pawsey0364 -p debug -N1 -n1 -c 16 --mem=40G -t 00:20:00 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; OMP_NUM_THREADS=16 python $R/research/joint/figs/pool_epoch_maps_v11i.py" 2>&1 | grep -vE "kfd|amdsmi|Warn"
    echo "$(date): maps remade after $now"; seen=$now
    grep "^BUDGET" $N/logs/pool_pick_v11i.txt | while read _ f cell days e; do      # the budget traces (research/joint/budget)
      sbatch --output=$N/logs/budget_v11i_e${e}_$(basename $f .pt).log --export=ALL,VERSION=joint_v11i,POOL_STATE=$f,SNAP=$N/joint_v11i_pool/snapshots/epoch_$(printf %03d $e).pt,CELL=$cell,DAYS=$days $R/research/joint/budget/budget_one.slurm
    done
  fi
  sleep 120
done

#!/bin/bash
# ./step.sh HOLDER train|eval|smoke [JOINT_RUN]: one attempt as a job step in the held allocation (holder.slurm).
# train: every GPU of the allocation (8 or 16 nodes); eval: 2 ranks (test, control); smoke: SMOKE=1 on 8 GPUs. Waits for the staging it needs.
# Cancel with  scancel HOLDER.STEP  (squeue -s); the allocation and its staged data stay.
set -euo pipefail
# no --mem in a GPU allocation (the cli_filter refuses it), and no inherited per-task CPU settings (srun refuses both)
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
H=$1; MODE_=$2; RUNNAME=${3:-joint_fold}
VENV=/software/projects/pawsey0364/txs156/venvs/om2-emulator
NODES=$(SLURM_TIME_FORMAT=standard squeue -j $H -h -o %N)
FIRSTNODE=$(scontrol show hostnames "$NODES" | head -n 1)
NN=$(scontrol show hostnames "$NODES" | wc -l)
MARK=STAGED_TRAIN; [ "$MODE_" = eval ] && MARK=STAGED_ALL; [ "$MODE_" = pool ] && MARK=STAGED_TRAIN; [ "$MODE_" = stab ] && MARK=STAGED_ALL
until srun --jobid=$H --overlap --network=no_vni -N $NN --ntasks-per-node=1 -c 1 bash -c "[ -f /tmp/om2-joint/$MARK ]" 2>/dev/null; do sleep 30; done
export DEADLINE=$(( $(date -d "$(SLURM_TIME_FORMAT=standard squeue -j $H -h -o %e)" +%s) - ${RESERVE:-0} ))   # RESERVE: seconds kept at the end for free runs
export MIOPEN_FIND_MODE=FAST MIOPEN_USER_DB_PATH=/tmp/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/miopen/comgr
# compile caches: node-local (fixed paths, so entries stay valid between jobs), seeded from a persistent copy on /scratch
# before the run and merged back after it (rsync: atomic per file, existing entries kept): a new job with unchanged code
# skips the ~25 min compile (2026-12-16)
export TRITON_CACHE_DIR=/tmp/cc/triton TORCHINDUCTOR_CACHE_DIR=/tmp/cc/inductor PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=${CC_THREADS:-1}   # compile in-process: 8 ranks x a worker pool each ran a node out of host memory (2026-12-15)
export MIOPEN_USER_DB_PATH=/tmp/cc/miopen/db MIOPEN_CUSTOM_CACHE_DIR=/tmp/cc/miopen/cache AMD_COMGR_CACHE_DIR=/tmp/cc/miopen/comgr
STORE=/scratch/pawsey0364/txs156/OM2-emulator/native/compile_cache_v16e   # v12 (2026-12-21): its own, empty at first; v5s had 340,000 files (111 GB) of every version since 12-17, ~25 min to copy in
# cache_sync out sends back only what this command compiled (files newer than its start mark): the store holds
# the variants in use, not every one ever compiled (262 GB, 8 min to copy in, 2026-12-16)
MARK_CC=/tmp/cc.start.$RUNNAME.$(date +%s)
cache_sync() {   # cache_sync in|out: on every node of the allocation, one task each
    if [ "$1" = in ]; then c="mkdir -p /tmp/cc $STORE; flock /tmp/cc.lock rsync -a --ignore-existing $STORE/ /tmp/cc/; touch $MARK_CC"
    else c="cd /tmp/cc && find . -type f -newer $MARK_CC -print0 | flock /tmp/cc.lock rsync -a --ignore-existing --from0 --files-from=- /tmp/cc/ $STORE/"; fi
    srun --jobid=$H --overlap --network=no_vni -N $NN --ntasks-per-node=1 -c 1 bash -c "$c" || true
}
cache_sync in
# native/<run>/PAUSE: a training (re)start waits while it is there (free runs on its node), 30 min at most
if [ "$MODE_" = train ]; then for k in $(seq 360); do ls /scratch/pawsey0364/txs156/OM2-emulator/native/$RUNNAME/ | grep -q "^PAUSE" || break; sleep 5; done; fi
export HDF5_USE_FILE_LOCKING=FALSE JOINT_DATA=/tmp/om2-joint JOINT_RUN=$RUNNAME MASTER_ADDR=$FIRSTNODE
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16e
case $MODE_ in
  train) export MODE=train SMOKE=${SMOKE:-0}
         # EXCLUDE=<node>: train on the other nodes (e.g. while a free run has that one); MASTER_ADDR on a training node
         if [ -n "${EXCLUDE:-}" ]; then
             NN=$((NN - 1)); X="-x $EXCLUDE"
             export MASTER_ADDR=$(scontrol show hostnames "$NODES" | grep -vx "$EXCLUDE" | head -n 1)
         else X=""; fi
         # 2026-12-22: v15 crashes now and then below Python (segfaults, a GPU memory fault): print where (faulthandler), and
         # start again from the last epoch here, as the holder allows only 8 tries; up to 40, while over 20 min are left
         export PYTHONFAULTHANDLER=1; D_=/scratch/pawsey0364/txs156/OM2-emulator/native/$RUNNAME; rm -f $D_/RESUME
         # HOUSE RULE (2026-12-23): never cancel a job; swap in place. research/swap/<holder job>.env, if there, is read before
         # every (re)start: it may set CODE (code folder), RUNNAME, and any setting (OOR_SHARE, TRAIN_GPUS, ...). To swap the
         # run: write the file, then end only the training step (scancel <job>.<step>, squeue -s): this loop starts the new one.
         SWAP=/scratch/pawsey0364/txs156/OM2-emulator/research/swap/$H.env; [ -f $SWAP ] || SWAP=/scratch/pawsey0364/txs156/OM2-emulator/research/swap/default.env   # 2026-12-24: a job without its own swap file (the chain's next ones) takes the default
         for a in $(seq 40); do
             if [ -f $SWAP ]; then set -a; source $SWAP; set +a; echo "$(date): swap file read: $(tr '\n' ' ' < $SWAP)"
                 cd ${CODE:-/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16e}; export JOINT_RUN=$RUNNAME
                 D_=/scratch/pawsey0364/txs156/OM2-emulator/native/$RUNNAME; mkdir -p $D_; fi
             # 2026-12-24 (the user): before every fresh retrain (a run with no checkpoint yet), prune the compile-cache store of
             # entries older than 3 h: each code version compiles its own set, so older versions' entries only slow every
             # job's copy-in (275k files / 134 GB took ~1 h; pruned to 63k / 36 GB). In the background, so the start isn't held
             if [ ! -e $D_/checkpoint.pt ]; then echo "$(date): fresh $RUNNAME: pruning the compile-cache store (entries > 3 h old)"
                 ( C_=$(date -d '3 hours ago' '+%F %T'); find $STORE/inductor $STORE/triton -type f ! -newermt "$C_" -delete; find $STORE/inductor $STORE/triton -mindepth 1 -type d -empty -delete ) > /dev/null 2>&1 & fi
             srun --jobid=$H --overlap $X -N $NN -n $((${TRAIN_GPUS:-8} * NN)) --ntasks-per-node=${TRAIN_GPUS:-8} -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" || true   # TRAIN_GPUS=7: the 8th for the pool
             if [ -e $D_/RESUME ] || [ -e $D_/DONE ] || [ -e $D_/STOP ] || [ $((DEADLINE - $(date +%s))) -lt 1200 ]; then break; fi
             echo "$(date): CRASH $a of $RUNNAME on ${MASTER_ADDR}: starting it again"; sleep 20
         done ;;
  eval)  export MODE=eval SMOKE=0   # (TORCHINDUCTOR_COMPILE_THREADS=4 here segfaulted at start, 2026-12-16)   # EVAL_NODE=<node>: on that node (e.g. beside a training run on the others)
         if [ -n "${EVAL_NODE:-}" ]; then export MASTER_ADDR=$EVAL_NODE; X="-w $EVAL_NODE"; else X=""; fi
         # several free runs on one node (ablations): each its own pair of GPUs, from its MASTER_PORT 29621.. (GPUs 0-1, 2-3, ...)
         PIN=""; if [ -n "${ABLATE:-}" ] && [ "${MASTER_PORT:-0}" -ge 29621 ] && [ "${MASTER_PORT:-0}" -le 29624 ]; then
             g=$(( (MASTER_PORT - 29621) * 2 )); PIN="export ROCR_VISIBLE_DEVICES=$g,$((g + 1)) HIP_VISIBLE_DEVICES=0,1;"; fi
         srun --jobid=$H --overlap $X -N 1 -n 2 -c 8 --gres=gpu:8 bash -c "$PIN source $VENV/bin/activate; python -u full.py" ;;
  pool) export MODE=pool SMOKE=0   # the drifted pool's free runs (full.pool_main) on POOL_NODE's last GPU, beside the training on the other 7
         srun --jobid=$H --overlap -w $POOL_NODE -N 1 -n 1 -c 8 --gres=gpu:8 bash -c "export ROCR_VISIBLE_DEVICES=7 HIP_VISIBLE_DEVICES=0; source $VENV/bin/activate; python -u full.py" || true ;;
  warm) export MODE=train SMOKE=0 MEMTEST=${WARM_BATCH:-2} MASTER_ADDR=${SMOKE_NODE:-$FIRSTNODE}; srun --jobid=$H --overlap -N 1 ${SMOKE_NODE:+-w $SMOKE_NODE} -n 8 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" ;;   # one full update on one node at the 16-node run's batch per GPU: its compiled graphs into the store first
  smoke) export MODE=train SMOKE=1 MASTER_ADDR=${SMOKE_NODE:-$FIRSTNODE}; srun --jobid=$H --overlap -N 1 ${SMOKE_NODE:+-w $SMOKE_NODE} -n 8 -c 8 --gres=gpu:8 bash -c "source $VENV/bin/activate; python -u full.py" ;;
esac
cache_sync out
# after training: the evaluation in the same allocation (staged data, no queue); a resume beyond the allocation's end
# falls back to the queue (full_train.slurm)
if [ "$MODE_" = train ]; then
    RUNDIR=/scratch/pawsey0364/txs156/OM2-emulator/native/$RUNNAME
    if [ -f $RUNDIR/DONE ]; then
        echo "$(date): training done, evaluating"; exec "$0" "$H" eval "$RUNNAME"
    elif [ -f $RUNDIR/RESUME ] && [ ! -f $RUNDIR/STOP ]; then
        rm -f $RUNDIR/RESUME; echo "out of time: the next holder resumes it (holder16_v4.slurm)"
    fi
fi

#!/bin/bash
# Spartan (UniMelb, NVIDIA A100 80 GB) version of step.sh: one training or evaluation attempt of joint_v16d as a job
# step inside a Slurm job that already holds the GPUs (no queue). Same model, losses and Python code as on Setonix;
# only the machine settings differ (folders, modules, CUDA instead of ROCm, no MIOpen, no --network=no_vni).
#
#   OM2_ROOT=<data folder> HOLD=<job id> ./step_spartan.sh train|eval|smoke [JOINT_RUN]
#
# Settings (environment variables):
#   OM2_ROOT      the data folder, laid out as on Setonix's /scratch/pawsey0364/txs156/OM2-emulator (native/, ice/,
#                 rerun_step/, ...). Required.
#   OM2_DATA      folder holding emulator_cache/coupler_weather_all_v1.pt (default $OM2_ROOT/cache_data)
#   OM2_SRC       the package code (default: src/ of this git checkout)
#   OM2_RESEARCH  the research code (default: research/ of this git checkout)
#   VENV          Python virtual environment with CUDA PyTorch, Lightning, xarray, netCDF4
#                 (default /data/gpfs/projects/punim2499/venvs/om2-emulator)
#   HOLD          the Slurm job to run in (default: the job this script runs in)
#   NODE          node of HOLD to use (default: its first node)
#   GPUS          number of GPUs, one rank each (default 1)
#   GPU_IDS       pin the ranks to these GPUs of the node, e.g. "2" or "0,1" (when other programs use the rest)
#   STAGE=0       read the data from OM2_ROOT instead of copying it to the job's node-local /tmp first
# Spartan's /tmp is a per-job folder on the node's local SSD (1.5 TB on the A100 nodes), wiped when the job ends; every
# step of the same job sees it, so the copy is made once per job.
set -euo pipefail
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
MODE_=$1; RUNNAME=${2:-joint_fold}
HERE=$(cd "$(dirname "$0")" && pwd)
export OM2_ROOT=${OM2_ROOT:?set OM2_ROOT to the data folder}
export OM2_SRC=${OM2_SRC:-$(cd "$HERE/../../src" && pwd)}
export OM2_RESEARCH=${OM2_RESEARCH:-$(cd "$HERE/.." && pwd)}
export OM2_DATA=${OM2_DATA:-$OM2_ROOT/cache_data}
VENV=${VENV:-/data/gpfs/projects/punim2499/venvs/om2-emulator}
H=${HOLD:-${SLURM_JOB_ID:?set HOLD to the job id that holds the GPUs}}
NODE=${NODE:-$(scontrol show hostnames "$(squeue -j $H -h -o %N)" | head -n 1)}
GPUS=${GPUS:-1}
STEP="srun --jobid=$H --overlap -w $NODE -N 1 --cpu-bind=none"
# The job's end (unix time): full.py stops cleanly before it
export DEADLINE=$(( $(date -d "$(squeue -j $H -h -o %e)" +%s) - ${RESERVE:-0} ))

# Copy the training data to the node's local disk once per job (as holder_*.slurm does on Setonix)
if [ "${STAGE:-1}" = 1 ]; then
    YEARS=${STAGE_YEARS:-"1970 2004"}; [ "$MODE_" = eval ] && YEARS=${STAGE_YEARS:-"1970 2018"}
    $STEP -n 1 -c 8 bash -c "
        set -e; mkdir -p /tmp/om2-native /tmp/om2-joint
        for y in \$(seq $YEARS); do
            echo $OM2_ROOT/native/train_\$y.pt /tmp/om2-native/
            echo $OM2_ROOT/ice/joint3_\$y.pt /tmp/om2-joint/
            echo $OM2_ROOT/ice/atm_\$y.pt /tmp/om2-joint/
        done | xargs -P 8 -n 2 rsync -a --inplace
        echo \"\$(hostname): staged, \$(df -h /tmp | tail -1)\""
    export JOINT_DATA=/tmp/om2-joint
fi

# CUDA settings in place of Setonix's ROCm/MIOpen ones; compile caches in a persistent folder so a new job with
# unchanged code skips the long first compile
CC=${COMPILE_CACHE:-$OM2_ROOT/native/compile_cache_spartan}; mkdir -p $CC
export TRITON_CACHE_DIR=$CC/triton TORCHINDUCTOR_CACHE_DIR=$CC/inductor PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=${CC_THREADS:-1} HDF5_USE_FILE_LOCKING=FALSE PYTHONFAULTHANDLER=1
export JOINT_RUN=$RUNNAME MASTER_ADDR=$NODE MASTER_PORT=${MASTER_PORT:-29531}
PIN=""; [ -n "${GPU_IDS:-}" ] && PIN="export CUDA_VISIBLE_DEVICES=$GPU_IDS;"
RUN="$PIN module load CUDA/12.8.0 2>/dev/null || true; source $VENV/bin/activate; cd $HERE; python -u full.py"

case $MODE_ in
  train) export MODE=train SMOKE=${SMOKE:-0}; $STEP -n $GPUS -c 8 bash -c "$RUN" ;;
  smoke) export MODE=train SMOKE=1;           $STEP -n $GPUS -c 8 bash -c "$RUN" ;;
  eval)  export MODE=eval SMOKE=0;            $STEP -n 2 -c 8 bash -c "$RUN" ;;   # rank 0 the test free run, rank 1 the control
  *) echo "mode must be train, smoke or eval"; exit 1 ;;
esac

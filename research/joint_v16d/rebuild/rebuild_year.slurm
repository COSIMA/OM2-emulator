#!/bin/bash
#SBATCH --job-name=om2-ugrid
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/rebuild/year_%x_%j.log
# rebuild_year.slurm YEAR: one year's ugrid files (2026-12-16's scripts, research/joint/ugrid), from inputs pulled from
# Mediaflux onto targets 46-48: vel, eta, icevel, rest_heat_v4 together, then rest_tau_u (230 GB), then trainu + joint3u
Y=$1; module load pytorch/2.13.0-rocm7.2.4; export HDF5_USE_FILE_LOCKING=FALSE
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/ugrid; LG=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/rebuild
run() { srun --overlap -n1 -c$2 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u $1 $Y" > $LG/$(basename ${1%.py})_$Y.log 2>&1 && echo "$(date +%T) $Y $1 ok" || echo "$(date +%T) $Y $1 FAIL"; }
T0=$(date +%s)
run ingest_u.py 16 & run ingest_eta.py 16 & run /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v16d/rebuild/ingest_ice_u_v2.py 32 & run prep_heat_v4.py 32 & wait
run prep_tau_u.py 64
run patch_u.py 32
echo "$(date +%T) $Y done in $(( $(date +%s) - T0 )) s"

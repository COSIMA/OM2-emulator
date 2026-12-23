#!/bin/bash
# Back up OM2-emulator data on /scratch to Mediaflux (UniMelb):
#   sbatch mf_upload.slurm <dest under OM2-emulator/> <source dir or file>...
# e.g.  sbatch mf_upload.slurm rerun /scratch/.../OM2-emulator/rerun/1970   -> .../OM2-emulator/rerun/1970
# Credentials: the secure token in ~/.Arcitecta/mflux.cfg (mode 600, made by make_setonix_mf_token.sh from Spartan).
# Checksums verified per file (--csum-check). Something counts as backed up only if the log ends "Failed files: 0".
# Never deletes anything here or on Mediaflux (no --sync-delete-assets).
#SBATCH --job-name=om2-mf
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/mf/upload_%j.log
set -uo pipefail
DEST=/projects/proj-6700_oceanensembles-1128.4.1306/tsohail/OM2-emulator/$1; shift
MF=/software/projects/pawsey0364/txs156/unimelb-mf-clients-0.8.8/bin/unix
WORKERS=${WORKERS:-4}
echo "$(date): $* -> $DEST ($WORKERS workers)"; du -sb --apparent-size "$@" | awk '{s += $1} END {printf "%.1f GB to send\n", s / 1e9}'
T0=$(date +%s)
$MF/unimelb-mf-upload --mf.config ~/.Arcitecta/mflux.cfg --dest "$DEST" --create-parents --csum-check \
    --nb-workers $WORKERS --nb-retries 5 --split --log-dir /scratch/pawsey0364/txs156/OM2-emulator/native/logs/mf "$@"
STATUS=$?
echo "$(date): exit $STATUS after $(( $(date +%s) - T0 )) s"

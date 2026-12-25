#!/bin/bash
#SBATCH --job-name=om2-mfpull
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100000M
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/mfpull_%j.log
# The training set (and the balance fit's 1985 files) were on /scratch targets 22-29, 50, 51, which read at 2-16 MB/s
# since 2026-12-22. Pull each file's 14 Dec 2026 copy from Mediaflux onto targets 46-48 (CRC32 checked against Mediaflux's),
# check its size against the file on /scratch, then rename it over that file, which frees the slow copy.
set -u
MF=/software/projects/pawsey0364/txs156/unimelb-mf-clients-0.8.8/bin/unix/unimelb-mf-download
REM=/projects/proj-6700_oceanensembles-1128.4.1306/tsohail/OM2-emulator
ROOT=/scratch/pawsey0364/txs156/OM2-emulator
NEW=$ROOT/fastcopy
pull() {   # one path relative to ROOT
    rel=$1; d=$NEW/$(dirname $rel); mkdir -p $d; lfs setstripe -c 3 -o 46,47,48 $d 2>/dev/null
    old=$ROOT/$rel; new=$d/$(basename $rel); t0=$(date +%s)
    lg=$d/.log_$(basename $rel)
    ok() { grep -qE "Downloaded assets: +1 files" $lg && grep -qE "Failed assets: +0 files" $lg && ! grep -qiE "error|exception|mismatch" $lg; }
    if ! { [ -f $new ] && [ "$(stat -c %s $new)" = "$(stat -c %s $old)" ] && ok; }; then     # not already pulled and checked
        rm -f $new
        if ! $MF --mf.config $HOME/.Arcitecta/mflux.cfg --csum-check --nb-retries 3 --quiet --out $d $REM/$rel > $lg 2>&1; then
            echo "$(date +%T) FAIL download $rel"; return; fi
    fi
    if [ "$(stat -c %s $new 2>/dev/null)" != "$(stat -c %s $old)" ]; then echo "$(date +%T) FAIL size $rel"; return; fi
    if ! ok; then echo "$(date +%T) FAIL log $rel"; return; fi
    mv -f $new $old && echo "$(date +%T) moved $rel $(( $(stat -c %s $old) / 1000000 / ($(date +%s) - t0 + 1) )) MB/s ost $(lfs getstripe -y $old | grep -oE 'l_ost_idx: *[0-9]+' | grep -oE '[0-9]+$' | tr '\n' ',')"
}
export -f pull; export MF REM ROOT NEW
{ echo rerun_step/output060/ocean/ocean_step_flux__1985_01.nc; echo rerun_step/output063/ocean/ocean_step_flux__1985_10.nc
  echo rerun_step/output063/ocean/ocean_step_flux__1985_12.nc; echo rerun_step/output060/ocean/ocean_daily.nc
  echo cache/coupler_weather_all_v1.pt
  for y in $(seq 1970 2004); do echo native/train_$y.pt; echo ice/joint3_$y.pt; echo ice/atm_$y.pt; done; } | xargs -P ${PAR:-12} -I{} bash -c 'pull {}'
echo "$(date +%T) DONE"

#!/bin/bash
# for each year, once the pull has moved all its inputs (and the next year's step files, the year before's year_, strocnT_, atm_),
# submit rebuild_year.slurm for it. Runs inside a compute job.
R=/scratch/pawsey0364/txs156/OM2-emulator; LIST=$R/research/joint_v16d/rebuild_inputs.txt; PULL=$1
need() {   # inputs of year $1
    grep -E "_$1\.pt$|^rerun/$1/|^rerun/$(( $1 + 1 ))/ocean/ocean_step_(snap|flux)__$(( $1 + 1 ))_01" $LIST | grep -vE "^ice/ice_year_"; echo ice/ice_year_1970.pt; echo ice/joint3_$1.pt; echo native/train_$1.pt; echo ice/atm_$1.pt
    for y in $(seq $(( 4 * ($1 - 1970) )) $(( 4 * ($1 - 1970) + 3 ))); do grep -E "rerun_step/output$(printf %03d $y)/" $LIST; done
    [ $1 -gt 1970 ] && grep -E "^(native/year|ice/strocnT|ice/atm)_$(( $1 - 1 ))\.pt$" $LIST
    [ $1 -eq 1970 ] || true; grep -E "rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc" $LIST
}
for Y in $(seq 1970 2018); do
    need $Y | sort -u > /tmp/need_$Y
    # ready = every input exists with no stripe on the slow targets (22-29, 50, 51)
    until ! { cd $R; while read f; do [ -f $f ] || { echo $f; continue; }; lfs getstripe -y $f | grep -oE "l_ost_idx: *[0-9]+" | grep -qE " (2[2-9]|50|51)$" && echo $f; done < /tmp/need_$Y | grep -q .; }; do
        grep FAIL $PULL 2>/dev/null | grep -qFf /tmp/need_$Y && { echo "$(date +%T) $Y input FAILED"; break; }
        sleep 120; done
    echo "$(date +%T) $Y inputs in ($(wc -l < /tmp/need_$Y) files): $(sbatch --parsable -J om2-ugrid$Y $R/research/joint_v16d/rebuild/rebuild_year.slurm $Y)"
done
echo "$(date +%T) all submitted"

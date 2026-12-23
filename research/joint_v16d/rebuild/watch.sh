#!/bin/bash
# for each year, once the pull has moved all its inputs (and the next year's step files, the year before's year_, strocnT_, atm_),
# submit rebuild_year.slurm for it. Runs inside a compute job.
R=/scratch/pawsey0364/txs156/OM2-emulator; LIST=$R/research/joint_v16d/rebuild_inputs.txt; PULL=$1
need() {   # inputs of year $1
    grep -E "_$1\.pt$|^rerun/$1/|^rerun/$(( $1 + 1 ))/ocean/ocean_step_(snap|flux)__$(( $1 + 1 ))_01" $LIST | grep -vE "^(native/train|ice/joint3|ice/atm)_19|^(native/train|ice/joint3|ice/atm)_200[0-4]"
    for y in $(seq $(( 4 * ($1 - 1970) )) $(( 4 * ($1 - 1970) + 3 ))); do grep -E "rerun_step/output$(printf %03d $y)/" $LIST; done
    [ $1 -gt 1970 ] && grep -E "^(native/year|ice/strocnT|ice/atm)_$(( $1 - 1 ))\.pt$" $LIST
    [ $1 -eq 1970 ] || true; grep -E "rerun_step/output000/ice/OUTPUT/iceh_inst.1970-01.nc" $LIST
}
for Y in $(seq 1970 2018); do
    need $Y | sort -u > /tmp/need_$Y
    until [ $(grep -oE "moved [^ ]+" $PULL | cut -c7- | sort -u | comm -12 - /tmp/need_$Y | wc -l) -eq $(wc -l < /tmp/need_$Y) ]; do
        grep -q "FAIL" $PULL && grep FAIL $PULL | grep -qFf /tmp/need_$Y && { echo "$(date +%T) $Y input FAILED"; break; }
        sleep 60; done
    echo "$(date +%T) $Y inputs in ($(wc -l < /tmp/need_$Y) files): $(sbatch --parsable -J om2-ugrid$Y $R/research/joint_v16d/rebuild/rebuild_year.slurm $Y)"
done
echo "$(date +%T) all submitted"

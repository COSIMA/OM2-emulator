D=/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux; n=0
for y in $(seq 1972 1981); do for f in tas huss uas vas psl rsds rlds prra prsn; do ls $D/${f}_*_gr_${y}01010*.nc >/dev/null 2>&1 || { echo "missing $f $y"; n=1; }; done; done; exit $n

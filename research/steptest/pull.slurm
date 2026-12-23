#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/steptest/pull_%j.log
set -euo pipefail
S=txs156@gadi-dm.nci.org.au:/scratch/v46/txs156/access-om2/archive/1deg_jra55_iaf_omip2_cycle6_rerun_steptest/output000
D=/scratch/pawsey0364/txs156/OM2-emulator/research/steptest/data
for f in ocean_step_snap__1970_01.nc ocean_step_flux__1970_01.nc ocean_step_mixdownslope__1970_01.nc; do
  rsync -a --partial -e ssh $S/ocean/$f $D/ &
done
rsync -a -e ssh $S/ice/OUTPUT/iceh_inst.1970-01-01-05400.nc $D/ &
wait
ls -la $D
echo DONE

#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/pull_jrapt2_%j.log
# JRA55-do radiation and precipitation (what CICE gets beyond the bulk formulae's fields), 1970-71, and the
G=txs156@gadi-dm.nci.org.au; Q=/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-4-0/atmos/3hrPt
D=/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux
S="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=/tmp/jrapull-%r@%h -o ControlPersist=600"
for f in tas huss uas vas psl; do for y in $(seq 1972 1981); do
  rsync -a -e "$S" "$G:$Q/$f/gr/v20190429/${f}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_${y}01010000-${y}12312100.nc" $D/ &
done; wait; done
ls -la $D

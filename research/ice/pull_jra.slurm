#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/pull_jra_%j.log
# JRA55-do radiation and precipitation (what CICE gets beyond the bulk formulae's fields), 1970-71, and the
# conservative weights libaccessom2 remaps every field with (atm.nml: rmp_jrar_to_cict_CONSERV.nc).
G=txs156@gadi-dm.nci.org.au; Q=/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-4-0/atmos/3hr
D=/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux
S="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=/tmp/jrapull-%r@%h -o ControlPersist=600"
rsync -a -e "$S" $G:/g/data/ik11/inputs/access-om2/input_20201102/yatm_1deg/rmp_jrar_to_cict_CONSERV.nc $D/
for f in rsds rlds prra prsn; do for y in 1970 1971; do
  rsync -a -e "$S" "$G:$Q/$f/gr/v20190429/${f}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_${y}01010130-${y}12312230.nc" $D/ &
done; done; wait
ls -la $D

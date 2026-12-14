#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/pull_jra3_%j.log
# JRA55-do, the 9 fields CICE gets, 1982-2018 (FIRST..LAST), year by year (the remap of a year can start once its 9
# files are here: a .year_done marker), 4 rsync streams over one ssh connection (more streams were refused).
G=txs156@gadi-dm.nci.org.au; B=/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-4-0/atmos
D=/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux
export S="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=/tmp/jrapull3-%r@%h -o ControlPersist=3600"
$S $G true
for y in $(seq ${FIRST:-1982} ${LAST:-2018}); do
  { for f in rsds rlds prra prsn; do echo "$B/3hr/$f/gr/v20190429/${f}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_${y}01010130-${y}12312230.nc"; done
    for f in tas huss uas vas psl; do echo "$B/3hrPt/$f/gr/v20190429/${f}_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-4-0_gr_${y}01010000-${y}12312100.nc"; done; } |
  xargs -P 4 -I{} bash -c 'for t in 1 2 3; do rsync -a -e "$S" "'$G':{}" '$D'/ && exit 0; sleep 20; done; echo "FAILED {}"; exit 1'
  n=$(ls $D/*_${y}01010*.nc 2>/dev/null | wc -l)
  echo "$(date +%T) $y: $n files"; [ "$n" = 9 ] && touch $D/.done_$y && sbatch /scratch/pawsey0364/txs156/OM2-emulator/research/ice/atmos_one.slurm $y
done

#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=copy
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/ice/pull_rmp_%j.log
D=/scratch/pawsey0364/txs156/OM2-emulator/data/jra_flux
for f in rmp_jra55_cice_1st_conserve.nc rmp_jra55_cice_patch.nc; do
rsync -aL -e "ssh -o BatchMode=yes" txs156@gadi-dm.nci.org.au:/g/data/ik11/inputs/access-om2/input_20201102/common_1deg_jra55/$f $D/; done
ls -laL $D/rmp_jra55*

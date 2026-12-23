#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/join_patch_1997_%j.log
export HDF5_USE_FILE_LOCKING=FALSE
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/ugrid
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; [ -f /scratch/pawsey0364/txs156/OM2-emulator/ice/ugrid/icevel_1997.pt ] || python -u ice_u_seg.py 1997 join; [ -f /scratch/pawsey0364/txs156/OM2-emulator/native/ugrid/trainu_1997.pt ] || python -u patch_u.py 1997"

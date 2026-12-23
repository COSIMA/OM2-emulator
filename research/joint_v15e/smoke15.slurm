#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 128 --mem=220G -t 00:08:00 -J smoke15
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/smoke15_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15e
srun -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=28 NET_TOTAL=1; for x in "truth 0.25" "truth 0.5" "both 0.25" "both 0.5"; do set -- $x; CANCEL=$2 python -u swap.py 1980-06-30 $1 d3833_a90_e14_1.pt 2>&1 | sed "s/^SWAP/SWAP cancel $2/" & done; wait'

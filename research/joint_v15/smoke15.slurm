#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 128 --mem=220G -t 00:08:00 -J smoke15
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/smoke15_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK; export HDF5_USE_FILE_LOCKING=FALSE; cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15
srun -c 128 bash -c 'source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=28; for x in "truth d3833_a90_e14_1.pt 1980-06-30" "both d3833_a90_e14_1.pt 1980-06-30" "both d3803_a60_e14_1.pt 1980-05-31" "driftice d3833_a90_e14_1.pt 1980-06-30"; do set -- $x; python -u swap.py $3 $1 $2 & done; wait'

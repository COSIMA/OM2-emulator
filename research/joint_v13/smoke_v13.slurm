#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 64 --mem=110G -t 00:15:00 -J smoke_v13
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/smoke_v13_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v13
srun -c 64 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; OMP_NUM_THREADS=64 python -u smoke_v13.py"

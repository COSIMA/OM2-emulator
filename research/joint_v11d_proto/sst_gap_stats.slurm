#!/bin/bash
#SBATCH -A pawsey0364 -p work -N 1 -n 1 -c 32 --mem=100G -t 01:00:00 -J sstgap -o /scratch/pawsey0364/txs156/OM2-emulator/native/logs/sstgap_%j.log
module load pytorch/2.13.0-rocm7.2.4 >/dev/null 2>&1
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11d_proto
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; OMP_NUM_THREADS=32 python -u sst_gap_stats.py"

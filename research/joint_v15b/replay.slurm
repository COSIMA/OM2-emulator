#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 128 --mem=200G -t 00:12:00 -J replay
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/replay_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15b
srun -c 128 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export OMP_NUM_THREADS=32; for f in d11877_a139_e14_1_pre.pt d7638_a121_e14_2_pre.pt; do python -u replay.py \$f 0 & python -u replay.py \$f 0 x & done; wait"

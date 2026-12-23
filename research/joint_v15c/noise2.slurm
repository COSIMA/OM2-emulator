#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 120 --mem=180G -t 00:08:00 -J noise
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/noise_%j.log
module load pytorch/2.13.0-rocm7.2.4; unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
R=/scratch/pawsey0364/txs156/OM2-emulator/research; cd $R/joint_v15c
srun -c 120 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; export PYTHONSAFEPATH=1; for a in \"0.0078125 0\" \"0.0039 0\" \"0.0078125 0.0078125\" \"0.0009765 0.0009765\" \"0.0039 0.0039\"; do python -u noise.py $R/joint_v15c \$a & done; wait"

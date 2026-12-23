#!/bin/bash
#SBATCH --job-name=shallow
#SBATCH --account=pawsey0364
#SBATCH --partition=debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/shallow_mixed_%j.log
module load pytorch/2.13.0-rocm7.2.4
srun -c 32 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; OMP_NUM_THREADS=32 python -u /scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs/shallow_mixed.py"

#!/bin/bash
#SBATCH --job-name=ohcplot
#SBATCH --account=pawsey0364
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=30G
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/ohcplot_%j.log
module load pytorch/2.13.0-rocm7.2.4
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/joint/cpu_free/plot_ohc.py"

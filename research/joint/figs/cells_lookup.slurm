#!/bin/bash
#SBATCH --job-name=cells
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=40G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/cells_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python cells_lookup.py"

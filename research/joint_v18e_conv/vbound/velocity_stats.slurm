#!/bin/bash
#SBATCH --job-name=om2-vstats
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/vstats_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/vbound
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u velocity_stats.py"

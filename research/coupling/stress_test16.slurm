#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/coupling/stress_test16_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/coupling
bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u stress_test16.py"

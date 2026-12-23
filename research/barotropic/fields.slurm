#!/bin/bash
#SBATCH -A pawsey0364 -p debug -N1 -n1 -c 4 --mem=12G -t 00:05:00
#SBATCH -o /scratch/pawsey0364/txs156/OM2-emulator/research/barotropic/fields_%j.log
module load pytorch/2.13.0-rocm7.2.4
srun bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u /scratch/pawsey0364/txs156/OM2-emulator/research/barotropic/fields.py"

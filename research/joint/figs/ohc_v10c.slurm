#!/bin/bash
#SBATCH --job-name=ohcv10c
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=40G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/ohc_v10c_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint/figs
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; for l in test control; do python -u ohc_before_blowup_v8.py joint_v10_pool_free_024 \$l 'v10c (large-error x 0.05, pool with pre-blow-up states), epoch 24'; done"

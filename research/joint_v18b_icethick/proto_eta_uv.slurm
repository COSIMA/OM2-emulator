#!/bin/bash
#SBATCH --job-name=v11etauv
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/v11_proto_eta_uv_%j.log
module load pytorch/2.13.0-rocm7.2.4
cd /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11
srun -c 8 bash -c "source /software/projects/pawsey0364/txs156/venvs/om2-emulator/bin/activate; python -u proto_eta_uv.py"

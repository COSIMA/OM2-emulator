#!/bin/bash
#SBATCH --account=pawsey0364
#SBATCH --partition=work
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/research/verify/verify_%j.log
# md5 of every ocean_step_* file of 1970-2018 on Setonix against the year's COMPLETE list (from Gadi).
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_CPUS_PER_TASK=64
R=/scratch/pawsey0364/txs156/OM2-emulator/rerun
O=/scratch/pawsey0364/txs156/OM2-emulator/research/verify
check() {
  y=$1; cd $R/$y || { echo "$y NO_DIR"; return; }
  grep -E "ocean/ocean_step_" COMPLETE > $O/list_$y.md5
  n=$(wc -l < $O/list_$y.md5)
  if md5sum -c --quiet $O/list_$y.md5 > $O/fail_$y.txt 2>&1; then echo "$y OK $n files"; else echo "$y FAIL $n files: $(head -3 $O/fail_$y.txt | tr '\n' ' ')"; fi
}
export -f check; export R O
srun bash -c 'seq 1970 2018 | xargs -P 49 -I{} bash -c "check {}"' | sort
echo DONE

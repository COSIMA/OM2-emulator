#!/bin/bash
# keeps the v11 twin going on gpu-dev: when the current job leaves the queue, the next is submitted (it resumes both runs
# from their checkpoints); STOP_CHAIN in this directory ends it
D=/scratch/pawsey0364/txs156/OM2-emulator/research/joint_v11d; J=${1:?job}
while [ ! -e $D/STOP_CHAIN ]; do
  while squeue -j $J -h 2>/dev/null | grep -q .; do sleep 60; done
  [ -e $D/STOP_CHAIN ] && break
  for n in 1 2 3 4 5; do NJ=$(sbatch --parsable $D/holder_v11dtwin.slurm) && break; sleep 120; done
  echo "$(date): $J ended ($(sacct -j $J -X -n -o State,Elapsed | xargs)); submitted $NJ"
  echo $NJ > $D/CHAIN_CURRENT; J=$NJ
done

#!/bin/bash
#SBATCH --job-name=om2-nvme
#SBATCH --account=pawsey0364-gpu
#SBATCH --partition=gpu-dev
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/pawsey0364/txs156/OM2-emulator/native/logs/nvme_%j.log
mkdir -p /tmp/nv
for P in 1 4 16; do
  T0=$(date +%s.%N)
  for i in $(seq 1 $P); do dd if=/dev/zero of=/tmp/nv/f$i bs=64M count=$((64 * 16 / P)) oflag=direct status=none & done; wait
  echo "NVMe write $P streams: $(echo "64 / ($(date +%s.%N) - $T0)" | bc -l | cut -c1-5) GB/s"
  rm -f /tmp/nv/*
done
# Lustre read, one node, 16 streams over 4 files
T0=$(date +%s.%N)
for y in 1994 1995 1996 1997; do f=/scratch/pawsey0364/txs156/OM2-emulator/ice/joint3_$y.pt
  for k in 0 1 2 3; do dd if=$f of=/dev/null bs=64M skip=$((k*60)) count=60 iflag=direct status=none & done; done; wait
echo "Lustre read 16 streams: $(echo "61.7 / ($(date +%s.%N) - $T0)" | bc -l | cut -c1-5) GB/s"

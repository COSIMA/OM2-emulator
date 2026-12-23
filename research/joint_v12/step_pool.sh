#!/bin/bash
# 2026-12-22: as step.sh, the pool's free runs
case "$2:${3:-}" in pool:joint_v12_pool) exec /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15f/step_pool.sh "$1" pool joint_v15_pool ;; esac
exec /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v12/step_pool_v12.sh "$@"

#!/bin/bash
# 2026-12-22: v15 (fresh retrain) takes v12's place in the running allocation: the holder's trainings start v15's; everything else as before (step_v12.sh)
case "$2:${3:-}" in train:joint_v12_pool|train:joint_v12_bare) exec /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v15f/step.sh "$1" train "${3/v12/v15}" ;; esac
exec /scratch/pawsey0364/txs156/OM2-emulator/research/joint_v12/step_v12.sh "$@"

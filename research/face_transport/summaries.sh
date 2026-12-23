#!/bin/bash
# The free-run summaries of a test (as for test2_u00900_1981): TEST=<name> bash summaries.sh, inside cpu_small.slurm's environment
D=/scratch/pawsey0364/txs156/OM2-emulator/research/dissipation_sweep
for s in summarise_test2.py variability_test2.py arctic_budget.py; do echo "######## $s $TEST"; python -u $D/$s; done
TESTS="$TEST test2_u00900_1981" python -u $D/column_breadth.py

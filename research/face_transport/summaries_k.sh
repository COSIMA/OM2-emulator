#!/bin/bash
# column breadth and Arctic budget of TEST's members at dissipation 1.3e-3 only (test2_u00900_1981 is all 1.3e-3)
D=/scratch/pawsey0364/txs156/OM2-emulator/research/dissipation_sweep
export KAPPA=0.0013
echo "######## arctic_budget $TEST (kappa 1.3e-3)"; python -u $D/arctic_budget.py
TESTS="$TEST" python -u $D/column_breadth.py

"""One free-run test, a different native.DISSIPATION on every GPU: 8 strengths of the fold-aware NativeDissipation x 8 members (each member file
records its strength). Usage as native_freerun run: NETWORK OUT FIRST_YEAR LAST_YEAR."""
import os, sys
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from pathlib import Path
from Experiment import native as nat
from Experiment import native_freerun as fr

r = int(os.environ["SLURM_PROCID"])
nat.DISSIPATION = 0.0013 / nat.STEPS_PER_DAY * [1, 2, 4, 8, 16, 32, 64, 128][r]   # the fold-aware NativeDissipation
fr.run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))

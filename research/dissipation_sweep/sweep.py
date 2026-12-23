"""One free-run test, a different native.DISSIPATION on every GPU: 8 strengths x 8 members (each member file
records its strength). Usage as native_freerun run: NETWORK OUT FIRST_YEAR LAST_YEAR."""
import os, sys
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from pathlib import Path
from Experiment import native as nat
from Experiment import native_freerun as fr
MULTIPLES = [0, 1, 2, 4, 8, 16, 32, 64]                # x the daily value spread over the day (0.0013 / 16); 0 = undamped reference
nat.DISSIPATION = 0.0013 / nat.STEPS_PER_DAY * MULTIPLES[int(os.environ["SLURM_PROCID"])]
fr.run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))

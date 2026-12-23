import sys
from pathlib import Path
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native as nat, native_train as nt
T = Path("/scratch/pawsey0364/txs156/OM2-emulator/research/native_test")
nat.RERUN, nat.NATIVE_CACHE = T / "rerun", T / "native"
nt.RUN, nt.MINUTES, nt.VALID_YEAR, nt.VALID_DAYS = T / "native" / "run", float(sys.argv[1]), 1970, (1, 10)
nt.main()

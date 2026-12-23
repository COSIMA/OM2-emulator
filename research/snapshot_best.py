"""Keep every improved epoch's weights of a running training: RUN/best.pt -> RUN/snapshots/epoch_NNN.pt (NNN as in
epochs.csv), so a free run can start from any of them. Training itself is untouched (it replaces best.pt atomically).
    python snapshot_best.py RUN_DIR END      (ends with RUN/DONE or at END, the job's end in unix time)"""
import os, shutil, sys, time
from pathlib import Path
import torch
run, end = Path(sys.argv[1]), float(sys.argv[2])
out = run / "snapshots"; out.mkdir(exist_ok=True)
seen = None
while True:
    last = (run / "DONE").exists() or time.time() > end + 120
    m = (run / "best.pt").stat().st_mtime_ns
    if m != seen:
        tmp = out / "incoming.tmp"; shutil.copyfile(run / "best.pt", tmp)
        s = torch.load(tmp, map_location="cpu", weights_only=False)
        os.replace(tmp, out / f"epoch_{int(s['epoch']):03d}.pt"); seen = m
        print(time.strftime("%F %T"), "kept epoch", s["epoch"], flush=True)
    if last: break
    time.sleep(30)

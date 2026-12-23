"""A persistent worker for quick iteration (2026-12-16): one process per GPU on the holder's nodes that keeps the
process group, the compiled joint model and the GPU-held data between runs, and takes runs from a queue:
native/worker_cmd/<name>.job, each a list of lines KEY=VALUE (the same environment settings as step.sh runs: JOINT_RUN,
QUICK, EPOCHS, UPDATES_PER_EPOCH, AUG_P, CHK_AUG_P, CHECKER_WEIGHT, ANCHOR, ...), plus
  DO=train|stab|train+stab   what to run (default train+stab: the fine-tune, then the stability test of its result)
  FROM=<run>/<file>.pt       a new run's starting weights: copied to RUN/checkpoint.pt (its best reset, so the
                              run's first epoch is kept and tested), unless RUN already has a checkpoint
Each job: renamed .taken, run on every rank, .done (or .failed). Start with  ./step.sh HOLDER worker  (all nodes);
its output: native/logs/step_worker_<holder>.log. STOP_WORKER file in native/worker_cmd ends it.
"""
import os
import shutil
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

import fast
import full
import stability

QUEUE = full.ROOT / "native" / "worker_cmd"
BASE_ENV = dict(os.environ)


def next_job():
    jobs = sorted(QUEUE.glob("*.job"), key=lambda p: p.stat().st_mtime)
    if (QUEUE / "STOP_WORKER").exists():
        return "STOP", {}
    if not jobs:
        return None, {}
    p = jobs[0]
    taken = p.with_suffix(".taken")
    p.rename(taken)
    env = {}
    for line in taken.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return str(taken), env


def prepare(env):
    run = full.ROOT / "native" / env["JOINT_RUN"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").touch()
    for f in ("DONE", "RESUME"):
        (run / f).unlink(missing_ok=True)
    if "FROM" in env and not (run / "checkpoint.pt").exists():
        s = torch.load(full.ROOT / "native" / env["FROM"], map_location="cpu", weights_only=False)
        if "optimizer" in s:
            s["best"], s["since"] = float("inf"), 0
            torch.save(s, run / "checkpoint.pt.tmp"); os.replace(run / "checkpoint.pt.tmp", run / "checkpoint.pt")
        else:       # weights only (a best.pt): a fresh start from them
            shutil.copy(full.ROOT / "native" / env["FROM"], run / "start.pt")


def main():
    ctx = full.context()
    rank, world = ctx["rank"], ctx["world"]
    QUEUE.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(f"WORKER ready on {world} GPUs; queue {QUEUE}", flush=True)
    while True:
        msg = [next_job() if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(msg, src=0)
        name, env = msg[0]
        if name == "STOP":
            if rank == 0:
                print("WORKER stopping", flush=True)
            break
        if name is None:
            time.sleep(5)
            continue
        os.environ.clear(); os.environ.update(BASE_ENV); os.environ.update(env)
        full.configure()
        run = full.RUN
        start = run / "start.pt"
        t0, ok = time.time(), True
        try:
            if rank == 0:
                print(f"WORKER job {Path(name).stem}: {env}", flush=True)
                prepare(env)
            if world > 1:
                dist.barrier()
            full.START = start if start.exists() else full.ROOT / "native" / "joint_nomem" / "best.pt"
            do = env.get("DO", "train+stab")
            if "train" in do:
                full.train_main()
                if rank == 0 and not (run / "best.pt").exists():
                    raise RuntimeError("no best.pt after training")
            if "stab" in do:
                stability.main()
        except Exception:
            ok = False
            print(f"WORKER rank {rank} job {Path(name).stem} failed:\n{traceback.format_exc()}", flush=True)
        if rank == 0:
            os.replace(name, name.replace(".taken", ".done" if ok else ".failed"))
            print(f"WORKER job {Path(name).stem} {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min",
                  flush=True)
        if not ok:
            break       # a failed collective leaves the group unusable: restart the worker


if __name__ == "__main__":
    main()

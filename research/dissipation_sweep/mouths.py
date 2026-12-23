"""Candidate river-mouth cells: what the monthly file has on runoff, and the train years' runoff heat if not."""
import sys, numpy as np, xarray as xr
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as pool
with xr.open_dataset(pool.MONTHLY_PATH) as m:
    print([v for v in m.data_vars if any(k in v.lower() for k in ("runoff", "river", "pme", "hflux"))])
    for v in m.data_vars:
        if "runoff" in v.lower() or "river" in v.lower():
            print(v, m[v].dims, m[v].attrs.get("units"), m[v].attrs.get("long_name"))

import xarray as xr, sys
sys.path.insert(0, "/software/projects/pawsey0364/txs156/OM2-emulator/src")
from Experiment import native_pool as pool
with xr.open_dataset(pool.MONTHLY_PATH) as d:
    for v in d.data_vars:
        print(v, d[v].dims, {k: str(x)[:150] for k, x in d[v].attrs.items()})
with xr.open_dataset(pool.GRID_PATH) as g:
    print(list(g.data_vars))

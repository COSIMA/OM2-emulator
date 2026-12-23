"""The emulator's operators, old (stress_grid.cice_ops: no u-row H-1) and new (stress_grid_fold.cice_ops_fold),
applied to the merged t-cell stress, against what our data holds: native.u_to_t of MOM's raw tau (u-row H-1
included). January 1970, t-cells; by t-row. 2026-12-16."""
exec(open("stress_test15.py").read().split("for mode in (")[0])
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/research/joint")
import stress_grid, stress_grid_fold
mask = np.zeros(H * W, bool); mask[cells] = True; mask = mask.reshape(H, W)
uarea_ = uarea
old = stress_grid.cice_ops(cells, mask, ta, uarea_)
new = stress_grid_fold.cice_ops_fold(cells, mask, ta, uarea_)
row = cells // W
for k, b, s in (("tau_x", bx, sxT), ("tau_y", by, syT)):
    T = ((1 - aice) * np.nan_to_num(b) - aice * s).reshape(len(K), -1)[:, cells]          # (n, N)
    data = u_to_t(mom[k]).reshape(len(K), -1)[:, cells]
    for name, ops in (("old", old), ("new", new)):
        x = torch.from_numpy(T).float()
        pred = torch.where(torch.from_numpy(K % 2 == 1)[:, None], stress_grid.apply(ops[1], x), stress_grid.apply(ops[0], x)).numpy()
        d = data - pred
        out = []
        for lab, sel in (("all", np.ones(len(cells), bool)), ("t-row H-1", row == H - 1), ("t-row H-2", row == H - 2), ("rows < H-2", row < H - 2)):
            dd, mm = d[:, sel], data[:, sel]; ok = np.isfinite(dd) & np.isfinite(mm)
            out.append(f"{lab} {np.sqrt((dd[ok] ** 2).sum() / (mm[ok] ** 2).sum()):.3%}")
        print(f"{k} {name}: " + ", ".join(out), flush=True)

"""robustness of the spectra: energy spectra on day 510 (25 June 2006), emulator v5 epoch 22 against ACCESS-OM2, along i and along j, on the fields the loss sees"""
import numpy as np, torch
torch.Tensor.pin_memory = lambda self, *a, **k: self
import full; from full import T, nat, npl, fast; from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
npl.WEATHER_PATH = Path("/scratch/pawsey0364/txs156/OM2-emulator/cache/coupler_weather_all_v1.pt"); dev = torch.device("cpu")
grid, norm, step, ice, joint, losses, mask, area = full.build(dev); cells = torch.from_numpy(np.asarray(grid.ocean_cells)).long(); H, W = 300, 360
D = T.ROOT / "native/joint_v5_free_epoch_022r"; d = [q for q in torch.load(D / "diag_test.pt", weights_only=False) if q["day"] == 510][0]
e = d["oc"].double()[:6]; a = torch.load(T.ROOT / "native/train_2006.pt", weights_only=False, mmap=True)["daily"][175].double()
mu, sd = (x[0].double() for x in norm.state(torch.tensor([full.day_of("2006-06-25") * 16 + 8])))
def g(x): z = torch.zeros(6, H * W, dtype=torch.float64); z[:, cells] = (x - mu) / sd; return z.view(6, H, W)
Z = {"ACCESS-OM2": g(a), "Emulator v5": g(e)}
def along_i(z): p = torch.fft.rfft(z, dim=-1).abs().square().mean(1) / W ** 2; return W / np.arange(1, W // 2 + 1), p[:, 1:].numpy()
def along_j(z):     # each column carried on over the fold, as spectral_loss_j
    far_t = z.flip(-2).flip(-1); far_u = -torch.cat([torch.roll(z[..., :-1, :].flip(-2).flip(-1), -1, -1), torch.zeros_like(z[..., :1, :])], -2)
    far = torch.where(torch.tensor([0, 0, 0, 0, 1, 1]).bool()[:, None, None], far_u, far_t); l = torch.cat([z, far], -2)[..., :W // 2]; n = 2 * H
    p = torch.fft.rfft(l.transpose(-1, -2), dim=-1).abs().square().mean(1) / n ** 2; return n / np.arange(1, n // 2 + 1), p[:, 1:].numpy()

nm=["heat","salt","SST","SSS","u","v"]; J=cells//W
M=dict(torch.load(D/"free_test.pt",weights_only=False)["monthly"])
def zz(x,t): m_,s_=(q[0].double() for q in norm.state(torch.tensor([full.day_of(t)*16+8]))); return (x-m_)/s_
cases={"Feb 2005":(zz(M["2005-02"][:6].double(),"2005-02-15"),zz(M["2005-02"][12:18].double(),"2005-02-15")),"Mar 2005":(zz(M["2005-03"][:6].double(),"2005-03-15"),zz(M["2005-03"][12:18].double(),"2005-03-15")),"Jan 2006":(zz(M["2006-01"][:6].double(),"2006-01-15"),zz(M["2006-01"][12:18].double(),"2006-01-15")),"day 510":((e-mu)/sd,(a-mu)/sd)}
def grid_(z): o=torch.zeros(6,H*W,dtype=torch.float64); o[:,cells]=z; return o.view(6,H,W)
for c_,(ze,za) in cases.items():
    er=(ze-za).abs(); 
    for lab,keep in (("all cells",torch.ones_like(er,dtype=torch.bool)),("worst 1% of cells set to ACCESS",er<=er.quantile(.99,1,keepdim=True)),("worst 5% set to ACCESS",er<=er.quantile(.95,1,keepdim=True))):
        E_=grid_(torch.where(keep,ze,za)); A_=grid_(za); out=[]
        for f,l in ((along_i,"i"),(along_j,"j")):
            wl,p=f(E_); _,q=f(A_); out.append(l+": "+"; ".join(f"{nm[v]} "+"/".join(f"{p[v][(wl>=lo)&(wl<hi)].sum()/q[v][(wl>=lo)&(wl<hi)].sum():.2f}" for lo,hi in ((64,700),(16,64),(4,16),(2,4))) for v in (0,2,4,5)))
        print(f"OUT {c_} | {lab} | >64 / 16-64 / 4-16 / 2-4 cells | "+" || ".join(out))
    w_=torch.as_tensor(np.asarray(area.cpu())).double().reshape(-1)[cells]; print("OUT    variance emulator/ACCESS", {nm[v]:round(float((w_*ze[v]**2).sum()/(w_*za[v]**2).sum()),2) for v in (0,2,4,5)}, "share of squared error in the worst 1% of cells", {nm[v]:round(float((er[v]**2).topk(len(cells)//100).values.sum()/(er[v]**2).sum()),2) for v in (0,2,4,5)}, "worst 1% in rows 260+", {nm[v]:round(float((J[er[v].topk(len(cells)//100).indices]>=260).double().mean()),2) for v in (0,2,4,5)})

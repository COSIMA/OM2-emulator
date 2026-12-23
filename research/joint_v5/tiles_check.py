"""how much fine noise (2-3 cells along j) hides inside tiles of each size: epoch 22's free run, months 1 and 2"""
import numpy as np, torch
R="/scratch/pawsey0364/txs156/OM2-emulator/"; tm=np.load(R+"research/joint_v5/vbound/tmask.npy").astype(bool); c=np.flatnonzero(tm.ravel()); H,W=300,360
um=torch.load(R+"research/joint_v5/vbound/velocity_stats_u.pt",weights_only=False)["umask"].numpy()>0
M=dict(torch.load(R+"native/joint_v5_free_epoch_022r/free_test.pt",weights_only=False)["monthly"])
def G(v): g=np.zeros(H*W); g[c]=v; return g.reshape(H,W)
wet=G(um)>0; J=np.mgrid[:H,:W][0]; jt=J%60; edge=(jt<6)|(jt>=54)
def tile(z,s): return z.sum(keepdims=True) if s==300 else z.reshape(H//s,s,W//s,s).sum((1,3))
for mon in ("2005-02","2005-03"):
    x=M[mon].double().numpy()
    for nm,k in (("u",4),("v",5)):
        E=[]; ok=wet&np.roll(wet,1,0)&np.roll(wet,-1,0); ok[[0,-1]]=False
        for q in (x[k],x[k+12]): f=G(q); r=f-.25*(np.roll(f,1,0)+2*f+np.roll(f,-1,0)); E.append(np.where(ok,r**2,0))
        e,a=E; ex=e-a; order=np.sort(ex[ok])[::-1]; half=np.searchsorted(np.cumsum(order),.5*ex[ok].sum())/ok.sum()
        print(mon,nm,"fine j noise, whole ocean %.1fx; half of the excess sits in %.1f%% of cells"%(e.sum()/a.sum(),100*half))
        for s in (300,60,30,15):
            te,ta,tn=(tile(z,s) for z in (e,a,ok.astype(float))); g=tn>(.1*s*s if s<300 else 1); ratio=te[g]/ta[g]; l=np.log10(ratio)
            print("   tile %s: %d tiles; median %.1fx, 90%% %.1fx, max %.0fx; mean squared log mismatch %.2f"%(s if s<300 else "whole grid",g.sum(),np.median(ratio),np.percentile(ratio,90),ratio.max(),(l**2).mean()))
        e1,a1,n1=(tile(z,15) for z in (e,a,ok.astype(float))); big=lambda z:np.kron(z.reshape(5,4,6,4).sum((1,3)),np.ones((4,4))); g=n1>22
        r1=np.where(g,e1/np.maximum(a1,1e-30),0); r6=big(e1)/np.maximum(big(a1),1e-30); hid=g&(r1>3*r6)
        print("   15-cell pieces: %d; noisier than 3x their own 60-cell tile: %d (%.0f%%)"%(g.sum(),hid.sum(),100*hid.sum()/g.sum()))
        print("   share of the excess within 6 rows of a tile's top or bottom edge (nearly zeroed by the taper along j): %.0f%% (20%% if even); rows 294-299 alone %.0f%%"%(100*ex[edge].sum()/ex.sum(),100*ex[294:].sum()/ex.sum()))

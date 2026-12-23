"""Does the emulator's SST go below freezing (no frazil limit on SST) where the Nordic SST runs cold? Monthly means,
pilot 4's 750-update free run (8 members, dissipation 1.3e-3) against ACCESS-OM2 1981, from maps.npz."""
import numpy as np
m = np.load("/scratch/pawsey0364/txs156/OM2-emulator/research/nordic_flux/maps.npz")
lat, lon, A, acc, aice = m["glat"], m["glon"], m["area"], m["acc"], m["aice"]
emu = acc + m["test4_u00750_1981"]
sst_a, sst_e, sss = acc[:, 2], emu[:, 2], acc[:, 3]
tf = -0.054 * sss                                                    # MOM's linear freezing point, degC
for name, s in {"north of Iceland 66-69N 25-15W": (lat > 66) & (lat <= 69) & (lon > -25) & (lon < -15),
                "Nordic/Barents": (lat > 66) & (lat <= 80) & (lon > -30) & (lon < 60), "global": np.ones_like(lat, bool)}.items():
    print(f"\n{name}: by month Jan..Dec")
    print("  ACCESS-OM2 SST (area mean)       " + " ".join(f"{(x[s] * A[s]).sum() / A[s].sum():+6.2f}" for x in sst_a))
    print("  emulator SST                     " + " ".join(f"{(x[s] * A[s]).sum() / A[s].sum():+6.2f}" for x in sst_e))
    print("  ACCESS-OM2 area below freezing+0.1 " + " ".join(f"{(A[s] * (sst_a[k][s] < tf[k][s] + 0.1)).sum() / A[s].sum():5.0%}" for k in range(12)))
    print("  emulator area below freezing-0.1   " + " ".join(f"{(A[s] * (sst_e[k][s] < tf[k][s] - 0.1)).sum() / A[s].sum():5.0%}" for k in range(12)))
    print("  emulator coldest below freezing, C " + " ".join(f"{(sst_e[k][s] - tf[k][s]).min():+5.1f}" for k in range(12)))
    print("  ice fraction                     " + " ".join(f"{(x[s] * A[s]).sum() / A[s].sum():6.2f}" for x in aice))

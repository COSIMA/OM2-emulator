import time, torch
torch.set_num_threads(8); z = torch.randn(2, 2, 7, 492, 360); K = torch.randn(300, 492); Q = torch.randn(360, 360)
def t(nm, f):
    f(); a = time.time(); [f() for _ in range(3)]; print("OUT", nm, round((time.time() - a) / 3, 3), "s")
t("z @ K.T", lambda: z @ Q.T); t("K @ z", lambda: K @ z); t("transposed", lambda: (z.mT @ K.T).mT)

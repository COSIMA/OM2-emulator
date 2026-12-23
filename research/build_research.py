"""Research-informed training tests. Base: the 30-epoch stage-1 setting of screen run 11 (spectral 2, rollouts
1 -> 4 -> 12, fp16, constraint on). One change per test, two seeds each; 'all' combines them.
  pre   : loss on the network's raw output, before the budget constraint, plus a penalty on the global
          imbalance the constraint would remove (Chapman / Sha et al., CREDIT)
  chw   : MSE channel weights = 1 / variance of the true one-month change z(t+1)-z(t) (ACE2, Samudra 2)
  fold  : u, v, tau_x, tau_y change sign across the tripole fold in the first layer's padding
"""
import json, copy, sys
SRC = "/scratch/pawsey0364/txs156/OM2-emulator/snapshots/Ocean_Emulator_UNet_restoring_20261130.ipynb"
nb = json.load(open(SRC))
def src(c): return ''.join(c['source'])
sys.path.insert(0, "/scratch/pawsey0364/txs156/OM2-emulator/screen")
SCREEN_TAIL = open("/scratch/pawsey0364/txs156/OM2-emulator/screen/build.py").read().split("tail['source'] = \"\"\"")[1].split('"""')[0]

PRE = '''
# RESEARCH (pre): score the raw output and penalise the imbalance the constraint removes.
PRE_LOSS = True
IMBALANCE_WEIGHT = 1.0
'''
CHW = '''

# RESEARCH (chw): per-channel MSE weights, 1 / variance of the true one-month change (ocean, training months),
# scaled to a mean of 1.
_end = month_index[TRAIN[1]]
_ocean = mask > 0
_var = torch.stack([(state_z[1:_end + 1, v] - state_z[:_end, v])[:, _ocean].pow(2).mean() for v in range(len(PROGNOSTIC))])
_w = (1 / _var) / (1 / _var).mean()
channel_scale = _w.sqrt()[None, :, None, None]
print("channel weights:", dict(zip(PROGNOSTIC, _w.numpy().round(3))))
def mse(pred_t, target_t, mask, area, n_members):
    s = channel_scale.to(device=pred_t.device, dtype=pred_t.dtype)
    return field_loss(pred_t=pred_t * s, target_t=target_t * s, mask=mask, area=area, method="mse")
LOSSES = {"mse": (1.0, mse), "spectral": (SPECTRAL_WEIGHT, spectral)}
'''
FOLD = '''

# RESEARCH (fold): vector inputs (u, v, tau_x, tau_y) change sign across the tripole fold in the first layer.
import types
_P = len(PROGNOSTIC)
_vec = [PROGNOSTIC.index("u_surf"), PROGNOSTIC.index("v_surf")]
_vec = _vec + [_P + v for v in _vec] + [2 * _P + FORCING.index("tau_x"), 2 * _P + FORCING.index("tau_y")]
_sign = torch.ones(n_inputs); _sign[_vec] = -1
print("fold sign flipped on input channels", _vec)
def _fold_signed_forward(self, x, mask):
    p = self.padding
    x_fold = torch.flip(x[..., -p:, :], dims=(-2, -1)) * self.fold_sign.to(x.dtype)[None, :, None, None]
    x = torch.cat([x.new_zeros(*x.shape[:-2], p, x.shape[-1]), x, x_fold], dim=-2)
    x = torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)
    mask_fold = torch.flip(mask[..., -p:, :], dims=(-2, -1))
    mask = torch.cat([mask.new_zeros(*mask.shape[:-2], p, mask.shape[-1]), mask, mask_fold], dim=-2)
    mask = torch.cat([mask[..., -p:], mask, mask[..., :p]], dim=-1)
    ocean_cells = self.mask_conv(mask)
    scale = torch.where(ocean_cells > 0, self.kernel_area / (ocean_cells + 1e-6), torch.zeros_like(ocean_cells))
    return self.conv(x * mask) * scale, (ocean_cells > 0).to(mask.dtype)
_enc1 = model.tendency_network.enc1
_enc1.register_buffer("fold_sign", _sign, persistent=False)
_enc1.forward = types.MethodType(_fold_signed_forward, _enc1)
'''
SCORED_OLD = """            prediction = self.model(seen, forcing, self.mask)                             # month t+1
            prediction = self.constraint(prediction, seen[:, n_state:], t, t + 1, totals_before, totals)   # close the global budgets
            totals_before = totals
"""
SCORED_NEW = """            raw = self.model(seen, forcing, self.mask)                                    # month t+1
            prediction = self.constraint(raw, seen[:, n_state:], t, t + 1, totals_before, totals)   # close the global budgets
            if PRE_LOSS:   # RESEARCH (pre)
                shifts = [self.constraint.residual(raw, seen[:, n_state:], t, t + 1, b, totals_before, totals) for b in self.constraint.budgets]
                loss_parts["imbalance"] = loss_parts.get("imbalance", 0.0) + IMBALANCE_WEIGHT * sum(
                    (r / w.clamp_min(1e-30)).float().pow(2).mean() for r, w in shifts) / n_scored
            scored = raw if PRE_LOSS else prediction
            totals_before = totals
"""
TESTS = {"base": [], "pre": ["pre"], "chw": ["chw"], "fold": ["fold"], "all": ["pre", "chw", "fold"]}
made = []
for test, parts in TESTS.items():
    for seed in (42, 43):
        if test == "base" and seed == 42: continue          # = screen run 11
        name = f"res_{test}_s{seed}"
        n = copy.deepcopy(nb); C = n['cells']
        s4 = src(C[4])
        for a, b in [("STAGE1_SCHEDULE = {0: (0, 1), 15: (0, 4), 45: (0, 12)}", "STAGE1_SCHEDULE = {0: (0, 1), 5: (0, 4), 15: (0, 12)}"),
                     ("STAGE1_EPOCHS = 90", "STAGE1_EPOCHS = 30"),
                     ('SEED = int(os.environ.get("SEED", 42))', f"SEED = {seed}"),
                     ('f"unet_coupled_restoring_seed{SEED}"', f'"{name}"')]:
            assert s4.count(a) >= 1, a; s4 = s4.replace(a, b)
        s4 += "\nPRE_LOSS = False\n" + (PRE if "pre" in parts else "")
        C[4]['source'] = s4
        if "chw" in parts: C[21]['source'] = src(C[21]) + CHW
        if "fold" in parts: C[18]['source'] = src(C[18]) + FOLD
        s24 = src(C[24]); assert s24.count(SCORED_OLD) == 1
        s24 = s24.replace(SCORED_OLD, SCORED_NEW)
        a = "                    pred_t=prediction, target_t=self.state_z[t + 1]"; assert s24.count(a) == 1
        s24 = s24.replace(a, "                    pred_t=scored, target_t=self.state_z[t + 1]")
        C[24]['source'] = s24
        tail = copy.deepcopy(C[26]); tail['source'] = SCREEN_TAIL; tail['outputs'] = []
        n['cells'] = C[:27] + [tail]
        for cc in n['cells']:
            if cc['cell_type'] == 'code': cc['outputs'] = []; cc['execution_count'] = None
        json.dump(n, open(f"{name}.ipynb", "w"), indent=1); made.append(name)
print(" ".join(made))

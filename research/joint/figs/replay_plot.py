import re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/scratch/pawsey0364/txs156/OM2-emulator/"; X = {}
for l in open(R + "native/logs/replay_55423063.log", errors="ignore"):
    m = re.match(r"REPLAY (\S+) (\S+) s0 day (\d) step (\d+): eta' ([\d.e+-]+)@.* surface ([\d.e+-]+)@.* tau' ([\d.e+-]+)@", l)
    if m: X.setdefault((m[2][:5], m[1]), []).append(((int(m[3]) * 16 + int(m[4]) + 1) * 1.5, float(m[7]), float(m[6]), float(m[5])))
cases = [("d7638", "Antarctic case (from 30 Nov 1990)"), ("d1187", "Arctic case (from 9 July 2002)")]
fig, ax = plt.subplots(3, 2, figsize=(7.2, 7.2), dpi=200, sharex=True, sharey="row", facecolor="#fcfcfb")
rows = [("Stress on the water (N/m²)", 1), ("Surface current (m/s)", 2), ("Sea level away from normal (m)", 3)]
for c, (k, t) in enumerate(cases):
    for r, (n, v) in enumerate(rows):
        a = ax[r, c]; a.set_facecolor("#fcfcfb")
        for lab, col, nm in (("no-ice-friction", "#eb6834", "without ice friction"), ("friction", "#2a78d6", "with ice friction")):
            q = sorted(X[(k, lab)]); a.plot([z[0] for z in q], [z[v] for z in q], color=col, lw=2, label=nm)
            if r == 0: print(k, lab, len(q), "to hour", q[-1][0], "| max stress %.1f current %.2f level %.2f" % tuple(max(z[i] for z in q) for i in (1, 2, 3)), "| last", q[-1][1:])
        if r == 0: a.set_title(t, fontsize=10, loc="left", color="#0b0b0b")
        if c == 0: a.set_ylabel(n, fontsize=8.5, color="#52514e")
        a.grid(axis="y", color="#e1e0d9", lw=.7); a.tick_params(labelsize=8, colors="#52514e", length=0); a.set_ylim(bottom=0)
        for s in ("top", "right", "left"): a.spines[s].set_visible(False)
        a.spines["bottom"].set_color("#c3c2b7")
        if r == 2: a.set_xlabel("hours since the replay started", fontsize=8.5, color="#52514e")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(.985, .955))
fig.suptitle("Two blow-ups replayed with and without ice–water friction", x=.02, ha="left", fontsize=12, color="#0b0b0b")
fig.text(.02, .008, "Largest value anywhere in the ocean, every 6 h on day 1, then every 1.5 h. Same start and random numbers.", fontsize=7.5, color="#52514e")
fig.tight_layout(rect=(0, .025, 1, .93)); fig.savefig(R + "research/joint/figs/replay_ice_friction.png")

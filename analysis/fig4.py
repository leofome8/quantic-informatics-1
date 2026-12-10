import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import beta
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv("v3/qce_original.csv", dtype={"inst": str}); d["q"] = d.inst.str.split(".").str[0].astype(int); d["hit"] = d.p_opt >= 0.5
o = pd.read_csv("v3/orcamento_fixo.csv", dtype={"inst": str, "tag": str}).drop_duplicates(["family", "inst", "seed", "arm", "shots", "tag"])
o["bm"] = o.tag.str.replace("fixo", "").astype(float)
fig, ax = plt.subplots(1, 3, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
# (a)
qs = [6, 8, 10]; w = 0.2
sty = [("apcd", "seed50", "#c0392b", None, "APCD-QCE, fixed seed (as published)"), ("apcd", "fresh", "#c0392b", "////", "APCD-QCE, fresh noise"),
       ("af", "seed50", "#555555", None, "AF-QCE, fixed seed (as published)"), ("af", "fresh", "#555555", "////", "AF-QCE, fresh noise")]
for k, (v, m, c, h, lab) in enumerate(sty):
    for j, q in enumerate(qs):
        g = d[(d.variant == v) & (d["mode"] == m) & (d.q == q)].hit; x = g.sum(); n = len(g)
        lo = beta.ppf(.025, x, n - x + 1) if x > 0 else 0; hi = beta.ppf(.975, x + 1, n - x) if x < n else 1
        xpos = j + (k - 1.5) * w
        ax[0].bar(xpos, x / n, w, color="white" if h else c, edgecolor=c, hatch=h, label=lab if j == 0 else None)
        ax[0].errorbar(xpos, x / n, yerr=[[x / n - lo], [hi - x / n]], color="k", lw=.8, capsize=2)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"{q} qubits" for q in qs]); ax[0].set_ylim(0, 1.05)
ax[0].set_ylabel("runs whose final circuit returns\nthe optimum with p ≥ 0.5"); ax[0].set_title("(a) Authors' QCE code, seed removed", loc="left")
ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
# (b,c)
AS = [("Q-FIX-RAMP", "#000000", "-", "o", "Fixed ramp"), ("Q-FIX-CMA", "#1f5fa8", "-", "s", "Ramp angles by CMA-ES"), ("Q-EVO-WARM", "#c0392b", "--", "^", "Evolution from the ramp")]
for k, (fam, lab) in enumerate([("maxcut3", "Max-Cut"), ("sk", "SK")]):
    a = ax[k + 1]
    for n, alpha in [(16, 0.45), (18, 1.0)]:
        for arm, c, ls, mk, al in AS:
            g = o[(o.family == fam) & (o.n == n) & (o.arm == arm) & (o.bm <= 4)]
            s = g.groupby("bm").p_opt.agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75), "size"])
            s = s[s["size"] >= 20]
            a.plot(s.index, 100 * s["median"], ls=ls, marker=mk, ms=4, color=c, alpha=alpha, label=f"{al}, N = {n}")
    a.set_xscale("log", base=2); a.set_xlabel("budget (samples / 2^N)"); a.set_ylabel("median p(optimum) of kept circuit (%)")
    a.set_title(f"({'bc'[k]}) Fixed budget, {lab}", loc="left")
h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.69, 0.07), ncol=2)
fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig("fig4_qce_original_fixed_budget.png", dpi=220); fig.savefig("fig4_qce_original_fixed_budget.pdf")

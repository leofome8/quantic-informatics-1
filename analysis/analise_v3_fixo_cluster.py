import numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng = np.random.default_rng(31)
K = ["family", "inst", "seed", "arm", "shots", "tag"]
o = pd.read_csv("v3/orcamento_fixo.csv", dtype={"inst": str, "tag": str}).drop_duplicates(K)
o["bm"] = o.tag.str.replace("fixo", "").astype(float); o = o[~((o.n == 16) & (o.bm == 16))]
o["par"] = o.inst + "#" + o.seed.astype(str)
def holm(p):
    o_ = np.argsort(p); m = len(p); adj = np.empty(m); acc = 0
    for k, j in enumerate(o_): acc = max(acc, min(1, (m - k) * p[j])); adj[j] = acc
    return adj
def paired(g, a, b, met):
    A = g[g.arm == a].set_index("par"); B = g[g.arm == b].set_index("par"); A, B = A.align(B, join="inner", axis=0)
    if met == "p_opt":
        eps = 1e-6; d = np.log2(A[met].values + eps) - np.log2(B[met].values + eps)
    else:
        d = A[met].values - B[met].values
    return pd.DataFrame({"inst": A.inst.values, "d": d})
def unit_vals(P, fam):
    return P.d.values if fam != "setpart" else P.groupby("inst").d.median().values
def boot(P, fam, B=3000):
    if fam != "setpart":
        v = P.d.values; return np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    gs = [g.d.values for _, g in P.groupby("inst")]; out = np.empty(B)
    for b in range(B):
        pk = rng.integers(0, len(gs), len(gs)); out[b] = np.median(np.concatenate([gs[i][rng.integers(0, len(gs[i]), len(gs[i]))] for i in pk]))
    return out
rows = []
for (fam, n, bm), g in o.groupby(["family", "n", "bm"]):
    for a, b in [(x, "Q-FIX-RAMP") for x in sorted(set(g.arm) - {"Q-FIX-RAMP"})] + [("Q-EVO-WARM", "Q-FIX-CMA")]:
        for met in ("p_opt", "exp_ratio"):
            P = paired(g, a, b, met); u = unit_vals(P, fam); nz = u[u != 0]
            bs = boot(P, fam); lo, hi = np.quantile(bs, [.05, .95])
            rows.append(dict(family=fam, n=n, bm=bm, A=a, B=b, metric=met, units=len(u), med=np.median(P.d), lo90=lo, hi90=hi,
                             p=wilcoxon(nz).pvalue if len(nz) >= 5 else 1.0))
D = pd.DataFrame(rows); D["ph"] = np.nan
for k, gg in D.groupby(["A", "B", "metric"]): D.loc[gg.index, "ph"] = holm(gg.p.values)
for lab, m in [("eq15", np.log2(1.5)), ("eq2", 1.0), ("eq3", np.log2(3))]:
    D[lab] = np.where(D.metric == "p_opt", (D.lo90 >= -m) & (D.hi90 <= m), False)
D["eq_r"] = np.where(D.metric == "exp_ratio", (D.lo90 >= -0.02) & (D.hi90 <= 0.02), False)
D["verdict"] = np.where(D.ph < .05, np.where(D.med > 0, "A better", "B better"), "n.s.")
D.to_csv("out_C2_fixed_cluster.csv", index=False)
print(D[D.B == "Q-FIX-RAMP"].groupby(["metric", "A", "verdict"]).size().unstack(fill_value=0).to_string())
W = D[(D.A == "Q-EVO-WARM") & (D.B == "Q-FIX-CMA")]
print("=== WARM vs CMA"); print(W.groupby(["metric", "bm", "verdict"]).size().unstack(fill_value=0).to_string())
print(W[W.metric == "p_opt"].groupby("bm")[["eq15", "eq2", "eq3"]].sum())
print(W[W.metric == "exp_ratio"].groupby("bm")[["eq_r"]].sum())
print(W[(W.metric == "p_opt") & (W.bm == 4)][["family", "n", "units", "med", "lo90", "hi90", "ph", "verdict", "eq2"]].assign(ratio=lambda x: 2 ** x.med, lo=lambda x: 2 ** x.lo90, hi=lambda x: 2 ** x.hi90).round(3).to_string())

import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng = np.random.default_rng(7)
PUB = json.load(open("pub.json"))
# ---------------- R1 reproduction with tol = 0.01 vs tol = 1.0
def t1(rep, lab):
    lin = []; rb = np.random.default_rng(7)
    for (fit, inst, v), g in rep.groupby(["fitness", "inst", "variant"]):
        fin = g.sort_values("run").final.values; ref = float(g.ref.iloc[0])
        boot = ref / np.median(fin[rb.integers(0, len(fin), (5000, 7))], axis=1)
        lo, hi = np.quantile(boot, [.05, .95]); pub = PUB[inst][0 if v == "af" else 1]
        lin.append(dict(tol=lab, fitness=fit, inst=inst, variant=v.upper(), q=int(inst.split(".")[0]),
                        inside=lo - .015 <= pub <= hi + .015, succ=100 * float(np.mean(fin - ref <= 1.0)),
                        succ_strict=100 * float(np.mean(fin - ref <= 0.01)), gens=float(np.median(g.gens))))
    return pd.DataFrame(lin)
old = pd.read_csv("data/reproducao_qce.csv", dtype={"inst": str})
new = pd.read_csv("v3/reproducao_qce_tol.csv", dtype={"inst": str})
old = old[old.inst.str.split(".").str[0].astype(int) <= 10]
T = pd.concat([t1(old, "1.0"), t1(new, "0.01")])
R1 = T.groupby(["fitness", "variant", "tol"]).agg(inside=("inside", "sum"), n=("inside", "size"), succ=("succ", "mean"),
                                                 succ_strict=("succ_strict", "mean"), gens_med=("gens", "median")).round(1)
print("=== R1 reproduction, instances 6-10 qubits"); print(R1.to_string())
print(T.groupby(["fitness", "variant", "tol", "q"]).succ.mean().unstack().round(1).to_string())
R1.to_csv("out_R1_tol.csv")

# ---------------- R2 tuned engine on confirmatory set
K = ["family", "inst", "seed", "arm", "shots", "tag"]
def ler(p):
    d = pd.read_csv(p, dtype={"inst": str, "tag": str}); d["tag"] = d.tag.fillna(""); return d.drop_duplicates(K)
v2 = pd.concat([ler("data/confirmatoria.csv"), ler("data/n_grande.csv")])
ev = ler("v3/confirmatoria_evo.csv")
for d in (v2, ev):
    d["tto"] = d.hit_over_2n.astype(float).fillna(np.inf); d["par"] = d.inst + "#" + d.seed.astype(str); d["ceil"] = d.budget / 2.0 ** d.n
ev2 = ev.copy(); ev2["arm"] = ev2.arm + "*"
allx = pd.concat([v2, ev2])
def lr_pairs(g, a, b, sh):
    A = g[(g.arm == a) & (g.shots == sh)].set_index("par"); B = g[(g.arm == b) & (g.shots == sh)].set_index("par")
    A, B = A.align(B, join="inner", axis=0)
    c = np.minimum(A.ceil.values, B.ceil.values)
    x = np.where(A.tto.values <= c, A.tto.values, np.inf); y = np.where(B.tto.values <= c, B.tto.values, np.inf)
    with np.errstate(all="ignore"): lr = np.log2(x) - np.log2(y)
    lr[np.isinf(x) & np.isinf(y)] = 0; lr[np.isinf(x) & np.isfinite(y)] = 99; lr[np.isfinite(x) & np.isinf(y)] = -99
    return lr
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); acc = 0
    for k, j in enumerate(o): acc = max(acc, min(1, (m - k) * p[j])); adj[j] = acc
    return adj
CMP = [("Q-EVO-QAOA*", "Q-EVO-QAOA"), ("Q-EVO-WARM*", "Q-EVO-WARM"), ("Q-EVO-FREE*", "Q-EVO-FREE"),
       ("Q-EVO-WARM*", "Q-FIX-RAMP"), ("Q-EVO-QAOA*", "Q-FIX-RAMP"), ("Q-EVO-QAOA*", "Q-RAND-QAOA"), ("Q-EVO-FREE*", "Q-RAND-FREE")]
rows, prim = [], []
for a, b in CMP:
    pool = []
    for (fam, n), g in allx.groupby(["family", "n"]):
        for sh in (64, 256):
            lr = lr_pairs(g, a, b, sh)
            if len(lr) < 5: continue
            if sh == 256: pool.append(lr)
            nz = lr[lr != 0]; bs = np.median(lr[rng.integers(0, len(lr), (4000, len(lr)))], axis=1)
            lo, hi = np.quantile(bs, [.05, .95])
            rows.append(dict(A=a, B=b, family=fam, n=n, shots=sh, pairs=len(lr), n_eff=len(nz), ratio=2 ** np.median(lr),
                             equiv=bool(lo >= -1 and hi <= 1), p=wilcoxon(nz).pvalue if len(nz) else 1.0))
    lr = np.concatenate(pool); nz = lr[lr != 0]; bs = np.median(lr[rng.integers(0, len(lr), (4000, len(lr)))], axis=1)
    lo, hi = np.quantile(bs, [.05, .95])
    prim.append(dict(A=a, B=b, pairs=len(lr), ratio=2 ** np.median(lr), lo90=2 ** lo, hi90=2 ** hi, equiv=bool(lo >= -1 and hi <= 1),
                     p=wilcoxon(nz).pvalue if len(nz) else 1.0))
R2 = pd.DataFrame(rows); P2 = pd.DataFrame(prim); P2["p_holm"] = holm(P2.p.values)
R2["testable"] = R2.n_eff >= 10; R2["ph"] = np.nan
for k, g in R2[R2.testable].groupby(["A", "B"]): R2.loc[g.index, "ph"] = holm(g.p.values)
R2["verdict"] = np.where(~R2.testable, "descriptive", np.where(R2.ph < .05, np.where(R2.ratio < 1, "A fewer", "B fewer"),
                                                                  np.where(R2.equiv, "equivalent", "inconclusive")))
print("=== R2 primary (256 shots pooled)"); print(P2.round(4).to_string())
print(R2.groupby(["A", "B", "verdict"]).size().unstack(fill_value=0))
P2.to_csv("out_R2_primary.csv", index=False); R2.to_csv("out_R2_settings.csv", index=False)
print("init-hit share tuned:", ev.groupby("arm").apply(lambda g: (g.hit_samples <= g.shots * {"Q-EVO-QAOA":4,"Q-EVO-WARM":16,"Q-EVO-FREE":16}.get(g.name,8)).mean(), include_groups=False).round(3).to_dict())

# ---------------- R3 fixed budget
o = ler("v3/orcamento_fixo.csv"); o["bm"] = o.tag.str.replace("fixo", "").astype(float)
o = o[~((o.n == 16) & (o.bm == 16))]
o["evals"] = o.budget / o.shots
o["par"] = o.inst + "#" + o.seed.astype(str)
S = o.groupby(["family", "n", "bm", "arm"]).agg(runs=("p_opt", "size"), p_opt=("p_opt", "median"), exp_ratio=("exp_ratio", "median"),
                                              found=("final_ratio", lambda x: (x >= 1 - 1e-9).mean()), evals=("evals", "first"),
                                              S=("S_half", "median"), n2q=("n_2q", "median")).reset_index()
S.to_csv("out_R3_fixed_summary.csv", index=False)
pv = S.pivot_table(index=["family", "n", "bm"], columns="arm", values="p_opt")
print("=== R3 median p_opt"); print((pv * 100).round(2).to_string())
pv2 = S.pivot_table(index=["family", "n", "bm"], columns="arm", values="exp_ratio"); print("=== median expected ratio"); print(pv2.round(3).to_string())
# paired vs ramp on p_opt and exp_ratio
rows = []
for (fam, n, bm), g in o.groupby(["family", "n", "bm"]):
    R = g[g.arm == "Q-FIX-RAMP"].set_index("par")
    for arm in sorted(set(g.arm) - {"Q-FIX-RAMP"}):
        A = g[g.arm == arm].set_index("par"); A2, R2_ = A.align(R, join="inner", axis=0)
        for met in ("p_opt", "exp_ratio"):
            d = A2[met].values - R2_[met].values; nz = d[d != 0]
            rows.append(dict(family=fam, n=n, bm=bm, arm=arm, metric=met, pairs=len(d), better=(d > 0).mean(),
                             med_diff=np.median(d), p=wilcoxon(nz).pvalue if len(nz) >= 5 else 1.0))
D = pd.DataFrame(rows); D["ph"] = np.nan
for k, g in D.groupby(["arm", "metric"]): D.loc[g.index, "ph"] = holm(g.p.values)
D["verdict"] = np.where(D.ph < .05, np.where(D.med_diff > 0, "arm better", "ramp better"), "n.s.")
D.to_csv("out_R3_vs_ramp.csv", index=False)
print("=== R3 vs ramp"); print(D.groupby(["metric", "arm", "verdict"]).size().unstack(fill_value=0).to_string())
print(D[(D.metric == "p_opt") & (D.verdict == "arm better")][["family", "n", "bm", "arm", "better", "med_diff"]].to_string())

# ---------------- R4 warm-started evolution vs angle-only optimisation (CMA) at fixed budget
rows = []
for (fam, n, bm), g in o.groupby(["family", "n", "bm"]):
    C = g[g.arm == "Q-FIX-CMA"].set_index("par"); W = g[g.arm == "Q-EVO-WARM"].set_index("par"); W, C = W.align(C, join="inner", axis=0)
    for met in ("p_opt", "exp_ratio"):
        d = W[met].values - C[met].values; nz = d[d != 0]
        rows.append(dict(family=fam, n=n, bm=bm, metric=met, pairs=len(d), warm_better=(d > 0).mean(), med_diff=np.median(d),
                         p=wilcoxon(nz).pvalue if len(nz) >= 5 else 1.0))
W4 = pd.DataFrame(rows); W4["ph"] = np.nan
for k, g in W4.groupby("metric"): W4.loc[g.index, "ph"] = holm(g.p.values)
W4["verdict"] = np.where(W4.ph < .05, np.where(W4.med_diff > 0, "WARM better", "CMA better"), "n.s.")
W4.to_csv("out_R4_warm_vs_cma.csv", index=False)
print("=== R4 WARM vs CMA"); print(W4.groupby(["metric", "bm", "verdict"]).size().unstack(fill_value=0).to_string())
# summary of vs-ramp by budget
print(D[D.metric == "p_opt"].groupby(["arm", "bm", "verdict"]).size().unstack(fill_value=0).loc[["Q-EVO-WARM", "Q-FIX-CMA"]].to_string())
# fold improvement over ramp at largest budget
for arm in ["Q-EVO-WARM", "Q-FIX-CMA"]:
    x = S[(S.arm == arm) & (S.bm == 4)].set_index(["family", "n"]).p_opt / S[(S.arm == "Q-FIX-RAMP") & (S.bm == 4)].set_index(["family", "n"]).p_opt
    print(arm, "fold vs ramp at 4*2^N:", x.round(2).to_dict())
# how many WARM runs changed the circuit at all (p_opt differs from ramp)
WR = o[o.arm.isin(["Q-EVO-WARM", "Q-FIX-RAMP"])].pivot_table(index=["family", "n", "bm", "par"], columns="arm", values="p_opt")
print("share of WARM runs whose final circuit differs from the ramp:", ((WR["Q-EVO-WARM"] - WR["Q-FIX-RAMP"]).abs() > 1e-12).groupby(level="bm").mean().round(3).to_dict())
print("evals per run at 4*2^N:", o[o.bm == 4].groupby("n").evals.first().to_dict())

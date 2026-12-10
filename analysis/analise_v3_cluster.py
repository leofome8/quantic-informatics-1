"""Re-analysis with the instance as the unit in set partitioning (seeds of one instance are not independent).
Max-Cut and SK: each seed is its own instance, so a pair is a unit. Set partitioning: per instance, the median of the
paired log2 ratios over its 10 seeds is the unit; bootstrap resamples instances, then seeds within instance."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
K = ["family", "inst", "seed", "arm", "shots", "tag"]
def ler(p):
    d = pd.read_csv(p, dtype={"inst": str, "tag": str}); d["tag"] = d.tag.fillna(""); return d.drop_duplicates(K)
df = pd.concat([ler("data/confirmatoria.csv"), ler("data/n_grande.csv")], ignore_index=True)
ev = ler("v3/confirmatoria_evo.csv"); ev["arm"] = ev.arm + "*"
df = pd.concat([df, ev], ignore_index=True)
df["tto"] = df.hit_over_2n.astype(float).fillna(np.inf); df["par"] = df.inst + "#" + df.seed.astype(str); df["ceil"] = df.budget / 2.0 ** df.n
PAIRS = [("P1", "Q-EVO-WARM", "Q-FIX-RAMP"), ("P2", "Q-EVO-QAOA", "Q-FIX-RAMP"), ("P3", "Q-EVO-QAOA", "Q-RAND-QAOA"), ("P4", "Q-EVO-FREE", "Q-RAND-FREE"),
         ("P5", "Q-QCE-APCD", "Q-FIX-RAMP"), ("P6", "Q-QCE-AF", "C-UNIF"), ("P7", "Q-EVO-WARM", "C-TABU"), ("P8", "Q-EVO-WARM", "C-GA"), ("P9", "Q-EVO-WARM", "C-SA"),
         ("T1", "Q-EVO-WARM*", "Q-FIX-RAMP"), ("T2", "Q-EVO-QAOA*", "Q-FIX-RAMP"), ("T3", "Q-EVO-QAOA*", "Q-RAND-QAOA"), ("T4", "Q-EVO-FREE*", "Q-RAND-FREE")]
rng = np.random.default_rng(2027)
def pairs(g, a, b, sh):
    A = g[(g.arm == a) & (g.shots == sh)].set_index("par"); B = g[(g.arm == b) & ((g.shots == sh) | (g.shots == 1))].set_index("par")
    A, B = A.align(B, join="inner", axis=0)
    c = np.minimum(A.ceil.values, B.ceil.values)
    x = np.where(A.tto.values <= c, A.tto.values, np.inf); y = np.where(B.tto.values <= c, B.tto.values, np.inf)
    with np.errstate(all="ignore"): lr = np.log2(x) - np.log2(y)
    lr[np.isinf(x) & np.isinf(y)] = 0; lr[np.isinf(x) & np.isfinite(y)] = 99; lr[np.isfinite(x) & np.isinf(y)] = -99
    return pd.DataFrame({"inst": A.inst.values, "lr": lr})
def units(P, fam):
    if fam != "setpart": return P.lr.values
    return P.groupby("inst").lr.median().values
def cboot(P, fam, B=4000):
    if fam != "setpart":
        v = P.lr.values; return np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    groups = [g.lr.values for _, g in P.groupby("inst")]; out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        out[b] = np.median(np.concatenate([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick]))
    return out
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); acc = 0
    for k, j in enumerate(o): acc = max(acc, min(1, (m - k) * p[j])); adj[j] = acc
    return adj
rows, prim = [], []
for cid, a, b in PAIRS:
    pool_units, pool_P = [], []
    for (fam, n), g in df.groupby(["family", "n"]):
        for sh in sorted(set(g.shots) - {1}):
            P = pairs(g, a, b, sh)
            if len(P) < 5: continue
            u = units(P, fam); nz = u[u != 0]; bs = cboot(P, fam); lo, hi = np.quantile(bs, [.05, .95])
            rows.append(dict(cmp=cid, A=a, B=b, family=fam, n=n, shots=sh, pairs=len(P), units=len(u), n_eff=len(nz),
                             ratio=2 ** np.median(P.lr), lo90=2 ** lo, hi90=2 ** hi, equiv=bool(lo >= -1 and hi <= 1),
                             p=wilcoxon(nz).pvalue if len(nz) else 1.0))
            if sh == 256: pool_units.append(u); pool_P.append((fam, P))
    u = np.concatenate(pool_units); nz = u[u != 0]
    # pooled bootstrap: resample within each setting by its own scheme, then take median of all
    bs = []
    for _ in range(1500):
        parts = []
        for fam, P in pool_P:
            if fam != "setpart": v = P.lr.values; parts.append(v[rng.integers(0, len(v), len(v))])
            else:
                groups = [g.lr.values for _, g in P.groupby("inst")]; pick = rng.integers(0, len(groups), len(groups))
                parts += [groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick]
        bs.append(np.median(np.concatenate(parts)))
    lo, hi = np.quantile(bs, [.05, .95]); allp = np.concatenate([P.lr.values for _, P in pool_P])
    prim.append(dict(cmp=cid, A=a, B=b, units=len(u), ratio=2 ** np.median(allp), lo90=2 ** lo, hi90=2 ** hi,
                     equiv15=bool(lo >= -np.log2(1.5) and hi <= np.log2(1.5)), equiv2=bool(lo >= -1 and hi <= 1), equiv3=bool(lo >= -np.log2(3) and hi <= np.log2(3)),
                     p=wilcoxon(nz).pvalue if len(nz) else 1.0))
R = pd.DataFrame(rows); PR = pd.DataFrame(prim)
for grp in (["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"], ["T1", "T2", "T3", "T4"]):
    m = PR.cmp.isin(grp); PR.loc[m, "p_holm"] = holm(PR[m].p.values)
R["testable"] = R.n_eff >= 6; R["ph"] = np.nan
for c, g in R[R.testable].groupby("cmp"): R.loc[g.index, "ph"] = holm(g.p.values)
R["verdict"] = np.where(~R.testable, "descriptive", np.where(R.ph < .05, np.where(R.ratio < 1, "A fewer", "B fewer"), np.where(R.equiv, "equivalent", "inconclusive")))
R.to_csv("out_C1_cluster_settings.csv", index=False); PR.to_csv("out_C1_cluster_primary.csv", index=False)
print(PR.round(4).to_string())
print(R.groupby(["cmp", "verdict"]).size().unstack(fill_value=0).to_string())
print(R[R.family == "setpart"][["cmp", "n", "shots", "units", "ratio", "lo90", "hi90", "p", "verdict"]].round(3).to_string())

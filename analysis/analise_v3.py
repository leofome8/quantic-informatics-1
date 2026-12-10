"""Analyses requested by the editorial report that need no new runs.
A1 paired ratio A/B with bootstrap CI and TOST (margin 0.5..2)
A2 hierarchical multiplicity (primary per comparison, Holm across 9; secondary Holm within comparison)
A3 solved-fraction curves (Kaplan-Meier style, censoring at each arm's ceiling)
A4 composite currency samples x two-qubit gates (robustness)
A5 decomposition of the seeded-estimator bias E + z0*SE
A6 design matrix
"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "code")
import qas_core2 as Q

K = ["family", "inst", "seed", "arm", "shots", "tag"]
def ler(f):
    d = pd.read_csv(f"data/{f}.csv", dtype={"inst": str, "tag": str}); d["tag"] = d.tag.fillna("")
    return d.drop_duplicates(K)
df = pd.concat([ler("confirmatoria"), ler("n_grande")], ignore_index=True)
df["tto"] = df.hit_over_2n.astype(float).fillna(np.inf)
df["par"] = df.inst + "#" + df.seed.astype(str)
df["ceil"] = df.budget / 2.0 ** df.n
PAIRS = [["Q-EVO-WARM", "Q-FIX-RAMP"], ["Q-EVO-QAOA", "Q-FIX-RAMP"], ["Q-EVO-QAOA", "Q-RAND-QAOA"], ["Q-EVO-FREE", "Q-RAND-FREE"],
         ["Q-QCE-APCD", "Q-FIX-RAMP"], ["Q-QCE-AF", "C-UNIF"], ["Q-EVO-WARM", "C-TABU"], ["Q-EVO-WARM", "C-GA"], ["Q-EVO-WARM", "C-SA"]]
rng = np.random.default_rng(2026)

def paired(g, a, b, sh, col="tto"):
    A = g[(g.arm == a) & (g.shots == sh)].set_index("par")
    B = g[(g.arm == b) & ((g.shots == sh) | (g.shots == 1))].set_index("par")
    A, B = A.align(B, join="inner", axis=0)
    # a censored run is censored at its own ceiling; when ceilings differ, compare at the common ceiling
    c = np.minimum(A.ceil.values, B.ceil.values)
    x = A[col].values.astype(float); y = B[col].values.astype(float)
    xa = np.where(A.tto.values <= c, x, np.inf); ya = np.where(B.tto.values <= c, y, np.inf)
    return xa, ya

def logratio(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log2(x) - np.log2(y)
    lr[np.isinf(x) & np.isinf(y)] = 0.0
    lr[np.isinf(x) & np.isfinite(y)] = 99.0     # A never hit within the common ceiling: worst for A
    lr[np.isfinite(x) & np.isinf(y)] = -99.0
    return lr

rows = []
for (fam, n), g in df.groupby(["family", "n"]):
    for sh in sorted(set(g.shots) - {1}):
        for i, (a, b) in enumerate(PAIRS):
            x, y = paired(g, a, b, sh)
            if len(x) < 5: continue
            lr = logratio(x, y)
            med = float(np.median(lr))
            bs = np.median(lr[rng.integers(0, len(lr), (4000, len(lr)))], axis=1)
            lo90, hi90 = np.quantile(bs, [.05, .95]); lo95, hi95 = np.quantile(bs, [.025, .975])
            nz = lr[lr != 0]
            p = 1.0 if len(nz) == 0 else wilcoxon(nz).pvalue
            rows.append(dict(cmp=f"P{i+1}", family=fam, n=n, shots=sh, A=a, B=b, pairs=len(lr), n_eff=len(nz),
                             ratio=2 ** med, lo95=2 ** lo95, hi95=2 ** hi95, lo90=2 ** lo90, hi90=2 ** hi90,
                             equiv=bool(lo90 >= -1 and hi90 <= 1), p=p))
A1 = pd.DataFrame(rows)

# ---- A2 hierarchical: secondary tests Holm within each comparison; cells with n_eff < 10 descriptive
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); acc = 0
    for k, j in enumerate(o):
        acc = max(acc, min(1, (m - k) * p[j])); adj[j] = acc
    return adj
A1["testable"] = A1.n_eff >= 10
A1["p_holm_within"] = np.nan
for c, g in A1[A1.testable].groupby("cmp"):
    A1.loc[g.index, "p_holm_within"] = holm(g.p.values)
def verdict(r):
    if not r.testable: return "descriptive"
    if r.p_holm_within < .05: return "A fewer" if r.ratio < 1 else "B fewer"
    return "equivalent" if r.equiv else "inconclusive"
A1["verdict"] = A1.apply(verdict, axis=1)

# primary per comparison: pooled over all settings at 256 shots, one-sample Wilcoxon on log ratios, Holm across the 9
prim = []
for i, (a, b) in enumerate(PAIRS):
    lrs = []
    for (fam, n), g in df.groupby(["family", "n"]):
        x, y = paired(g, a, b, 256)
        if len(x): lrs.append(logratio(x, y))
    lr = np.concatenate(lrs); nz = lr[lr != 0]
    bs = np.median(lr[rng.integers(0, len(lr), (4000, len(lr)))], axis=1)
    lo90, hi90 = np.quantile(bs, [.05, .95])
    prim.append(dict(cmp=f"P{i+1}", A=a, B=b, pairs=len(lr), ratio=2 ** np.median(lr),
                     lo90=2 ** lo90, hi90=2 ** hi90, equiv=bool(lo90 >= -1 and hi90 <= 1),
                     p=wilcoxon(nz).pvalue if len(nz) else 1.0))
PR = pd.DataFrame(prim); PR["p_holm"] = holm(PR.p.values)

A1.to_csv("out_A1_paired_ratio.csv", index=False); PR.to_csv("out_A2_primary.csv", index=False)
print("=== A2 primary (256 shots, pooled)"); print(PR.round(4).to_string())
print("=== A1 verdict counts per comparison")
print(A1.groupby(["cmp", "verdict"]).size().unstack(fill_value=0))
print("=== P1 per setting"); print(A1[A1.cmp == "P1"][["family", "n", "shots", "pairs", "ratio", "lo90", "hi90", "equiv", "verdict"]].round(2).to_string())

# ---- A3 solved-fraction curves
fams = [("maxcut3", "3-regular Max-Cut"), ("sk", "SK (±1)"), ("setpart", "Set partitioning")]
SHOW = ["Q-FIX-RAMP", "Q-EVO-WARM", "Q-EVO-QAOA", "Q-EVO-FREE", "Q-QCE-APCD", "Q-QCE-AF", "C-TABU", "C-SA", "C-GA", "C-UNIF"]
STY = {"Q-FIX-RAMP": ("#000000", "-"), "Q-EVO-WARM": ("#555555", "--"), "Q-EVO-QAOA": ("#888888", "-"),
       "Q-EVO-FREE": ("#888888", ":"), "Q-QCE-APCD": ("#c0392b", "-"), "Q-QCE-AF": ("#c0392b", ":"),
       "C-TABU": ("#1f5fa8", "-"), "C-SA": ("#1f5fa8", "--"), "C-GA": ("#1f5fa8", ":"), "C-UNIF": ("#999999", "-.")}
for N in (16, 20):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for k, (fam, lab) in enumerate(fams):
        g = df[(df.family == fam) & (df.n == N) & (df.shots.isin([1, 256]))]
        xs = np.logspace(-4, np.log10(16), 300)
        for arm in SHOW:
            t = g[g.arm == arm].tto.values
            if len(t) == 0: continue
            c = STY[arm]; ceil = g[g.arm == arm].ceil.max()
            xx = xs[xs <= ceil]
            ax[k].step(xx, [(t <= s).mean() for s in xx], where="post", color=c[0], ls=c[1], lw=1.4, label=f"{arm} (n={len(t)})" if k == 0 else arm)
        ax[k].axvline(1, color="k", lw=.8, ls=(0, (1, 3))); ax[k].set_xscale("log"); ax[k].set_title(f"{lab}, N = {N}")
        ax[k].set_xlabel("samples / 2^N")
    ax[0].set_ylabel("fraction of runs that sampled an optimum")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, [x.split(" (")[0] for x in l], loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .12, 1, 1)); fig.savefig(f"fig3_solved_fraction_N{N}.png", dpi=200); fig.savefig(f"fig3_solved_fraction_N{N}.pdf")

# ---- A4 composite currency: samples x max(1, two-qubit gates of the best circuit)
df["tto2q"] = df.tto * np.maximum(1, df.n_2q.fillna(0))
rows = []
for (fam, n), g in df.groupby(["family", "n"]):
    for i, (a, b) in enumerate(PAIRS[:6]):
        x, y = paired(g, a, b, 256, col="tto2q")
        if len(x) < 10: continue
        lr = logratio(x, y); nz = lr[lr != 0]
        rows.append(dict(cmp=f"P{i+1}", family=fam, n=n, pairs=len(x), ratio=2 ** np.median(lr), p=wilcoxon(nz).pvalue if len(nz) else 1.0))
A4 = pd.DataFrame(rows)
A4["p_holm_within"] = np.nan
for c, g in A4.groupby("cmp"): A4.loc[g.index, "p_holm_within"] = holm(g.p.values)
A4["verdict"] = np.where(A4.p_holm_within < .05, np.where(A4.ratio < 1, "A fewer", "B fewer"), "n.s.")
A4.to_csv("out_A4_composite.csv", index=False)
print("=== A4 composite currency"); print(A4.groupby(["cmp", "verdict"]).size().unstack(fill_value=0))
print(A4.groupby("cmp").ratio.median().round(2))
print("n_2q medians:", df[df.shots == 256].groupby("arm").n_2q.median().to_dict())

# ---- A6 design matrix
D = df.groupby(["family", "n", "arm", "shots"]).agg(runs=("seed", "size"), instances=("inst", "nunique"),
                                                   seeds=("seed", "nunique"), ceiling=("ceil", "max")).reset_index()
D.to_csv("out_A6_design_matrix.csv", index=False)
print("=== design totals", D.groupby(D.n <= 16).runs.sum().to_dict())

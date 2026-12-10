"""Analyses added for the QIP editorial assessment (v5). Uses only the frozen result files.
A censoring per setting; B conditional outcome after initialisation; C mixed-model equivalence for P1;
D ties between tuned and untuned engines; E three success criteria on the runs of the authors' code;
F tabu cost convention; G restricted mean and solved fraction at the common ceiling."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf
import warnings; warnings.filterwarnings("ignore")
K = ["family", "inst", "seed", "arm", "shots", "tag"]
def ler(p):
    d = pd.read_csv(p, dtype={"inst": str, "tag": str}); d["tag"] = d.tag.fillna(""); return d.drop_duplicates(K)
df = pd.concat([ler("data/confirmatoria.csv"), ler("data/n_grande.csv")], ignore_index=True)
ev = ler("v3/confirmatoria_evo.csv")
for d in (df, ev):
    d["tto"] = d.hit_samples.astype(float).fillna(np.inf); d["par"] = d.inst + "#" + d.seed.astype(str)
out = {}

# ---------------- A. censoring
df["cens"] = ~np.isfinite(df.tto) | (df.tto > df.budget)
A = df.groupby(["arm", "family", "n", "shots"]).agg(runs=("cens", "size"), cens=("cens", "mean"), ceil=("budget", "first")).reset_index()
A["ceil_over_2n"] = A.ceil / 2.0 ** A.n
A.to_csv("out_V5_A_censoring.csv", index=False)
q = A[A.shots.isin([1, 256])]
print("A. settings (shots 256 or classical):", len(q), "| with any censoring:", int((q.cens > 0).sum()),
      "| censored >= 50% (median undefined):", int((q.cens >= .5).sum()))
print(q[q.cens > 0].sort_values(["arm", "family", "n"]).round(2).to_string(index=False))
fit = q[(q.n <= 20)]
print("arms used for exponents with censoring >0 at some N:", sorted(fit[fit.cens > 0].arm.unique()))

# ---------------- B. conditional outcome after initialisation
def km_median(t, e):
    """Kaplan-Meier median for times t with event flag e (False = censored)."""
    o = np.argsort(t); t, e = t[o], e[o]; S = 1.0; n = len(t)
    for i in range(n):
        if e[i]:
            S *= (n - i - 1) / (n - i)
            if S <= .5: return t[i]
    return np.inf
rowsB = []
for arm, mu in (("Q-EVO-WARM", 8), ("Q-EVO-QAOA", 8)):
    for sh in (64, 256):
        c = mu * sh
        g = df[df.shots == sh]
        Aa = g[g.arm == arm].set_index("par"); Rr = g[g.arm == "Q-FIX-RAMP"].set_index("par")
        Aa, Rr = Aa.align(Rr, join="inner", axis=0)
        for name, X in ((arm, Aa), ("Q-FIX-RAMP", Rr)):
            late = X.tto.values > c
            t = np.minimum(X.tto.values[late], X.budget.values[late]) - c
            e = np.isfinite(X.tto.values[late]) & (X.tto.values[late] <= X.budget.values[late])
            rowsB.append(dict(arm=name, vs=arm, shots=sh, init_samples=c, runs=len(X), unsolved_after_init=int(late.sum()),
                              share_unsolved=late.mean(), km_median_after_init=km_median(t.astype(float), e)))
        both = (Aa.tto.values > c) & (Rr.tto.values > c)
        a = np.minimum(Aa.tto.values[both], Aa.budget.values[both]); b = np.minimum(Rr.tto.values[both], Rr.budget.values[both])
        lr = np.log2(a - c) - np.log2(b - c)
        fams = Aa.family.values[both]; insts = Aa.inst.values[both]
        u = pd.DataFrame({"lr": lr, "inst": insts, "fam": fams})
        u = pd.concat([u[u.fam != "setpart"].lr, u[u.fam == "setpart"].groupby("inst").lr.median()])
        rowsB.append(dict(arm="paired", vs=arm, shots=sh, init_samples=c, runs=int(both.sum()), units=len(u),
                          median_ratio_after_init=2 ** np.median(lr) if len(lr) else np.nan,
                          p=wilcoxon(u[u != 0]).pvalue if (u != 0).sum() > 5 else np.nan))
B = pd.DataFrame(rowsB); B.to_csv("out_V5_B_conditional.csv", index=False)
print("\nB. conditional outcome"); print(B.round(4).to_string(index=False))

# ---------------- C. mixed model for P1 at 256 shots
def pair_lr(g, a, b, sh, tto_b=None):
    X = g[(g.arm == a) & (g.shots == sh)].set_index("par"); Y = g[(g.arm == b) & ((g.shots == sh) | (g.shots == 1))].set_index("par")
    X, Y = X.align(Y, join="inner", axis=0)
    c = np.minimum(X.budget.values, Y.budget.values).astype(float)
    ya = Y.tto.values if tto_b is None else tto_b(Y)
    x = np.minimum(X.tto.values, c); y = np.minimum(ya, c)          # censored runs enter at the common ceiling
    return pd.DataFrame({"lr": np.log2(x) - np.log2(y), "inst": X.inst.values, "family": X.family.values, "n": X.n.values,
                         "cx": X.tto.values > c, "cy": ya > c, "xa": x / 2.0 ** X.n.values, "yb": y / 2.0 ** X.n.values, "c": c / 2.0 ** X.n.values})
P1 = pair_lr(df, "Q-EVO-WARM", "Q-FIX-RAMP", 256)
P1["nc"] = (P1.n - 15) / 5
m0 = smf.mixedlm("lr ~ 1", P1, groups=P1.inst).fit(reml=True)
m1 = smf.mixedlm("lr ~ C(family, Sum) + nc", P1, groups=P1.inst).fit(reml=True)
def ci(m, k="Intercept", z=1.6449):
    b, s = m.params[k], m.bse[k]; return 2 ** b, 2 ** (b - z * s), 2 ** (b + z * s)
r0, r1 = ci(m0), ci(m1)
print(f"\nC. P1 mixed model, {len(P1)} pairs, {P1.inst.nunique()} instances, censored pairs {int((P1.cx|P1.cy).sum())}")
print("  intercept only (random instance): ratio %.3f [90%%: %.3f, %.3f]" % r0)
print("  adjusted for family (sum-coded) and N: ratio %.3f [%.3f, %.3f]; slope in N per 5 variables: %.3f (p=%.2f)"
      % (*r1, 2 ** m1.params["nc"], m1.pvalues["nc"]))
for fam in ("maxcut3", "sk", "setpart"):
    s = P1[P1.family == fam]; mf = smf.mixedlm("lr ~ 1", s, groups=s.inst).fit(reml=True)
    print("  %s: %.3f [%.3f, %.3f]" % ((fam,) + ci(mf)))
out["C"] = dict(r0=r0, r1=r1)

# ---------------- D. ties between tuned and untuned engines
rowsD = []
for arm in ("Q-EVO-WARM", "Q-EVO-QAOA", "Q-EVO-FREE"):
    X = df[(df.arm == arm) & (df.shots == 256)].set_index("par"); Y = ev[(ev.arm == arm) & (ev.shots == 256)].set_index("par")
    X, Y = X.align(Y, join="inner", axis=0)
    same = (X.tto.values == Y.tto.values)
    rowsD.append(dict(arm=arm, pairs=len(X), identical=int(same.sum()), share_identical=same.mean(),
                      ratio_of_medians=np.median(np.minimum(Y.tto, Y.budget)) / np.median(np.minimum(X.tto, X.budget))))
    # ratio of medians vs ramp for both engines
for arm in ("Q-EVO-QAOA",):
    for lab, src in (("untuned", df), ("tuned", ev)):
        g = pd.concat([src[src.arm == arm], df[df.arm == "Q-FIX-RAMP"]])
        L = pair_lr(g, arm, "Q-FIX-RAMP", 256)
        print(f"  {arm} {lab}: median paired ratio vs ramp {2 ** np.median(L.lr):.2f} over {len(L)} pairs")
D = pd.DataFrame(rowsD); print("\nD. tuned vs untuned"); print(D.round(3).to_string(index=False))

# ---------------- E. three criteria on the authors' code
q = pd.read_csv("v3/qce_original.csv")
E = q.groupby(["variant", "mode"]).agg(runs=("run", "size"), stored_within_1=("success", "mean"), exact_E_within_1=("exact_success", "mean"),
                                       p_opt_ge_half=("p_opt", lambda s: (s >= .5).mean()), mean_p_opt=("p_opt", "mean")).reset_index()
q["stored_minus_exact"] = q.final - q.exact_E
E2 = q.groupby(["variant", "mode"]).stored_minus_exact.agg(["median", lambda s: (s < -1).mean(), lambda s: (s < 0).mean()])
E.to_csv("out_V5_E_criteria.csv", index=False)
print("\nE. authors' code, three criteria"); print(E.round(3).to_string(index=False)); print(E2.round(3))
# among fresh-noise runs that the stored value calls a success, how many really have p_opt >= 0.5
f = q[q["mode"] == "fresh"]
for v, g in f.groupby("variant"):
    s = g[g.success == 1]; print(f"  {v} fresh: stored success {len(s)}, of which p_opt>=0.5: {(s.p_opt >= .5).mean():.2f}; "
                                 f"stored failure {int((g.success == 0).sum())}, of which p_opt>=0.5: {(g[g.success == 0].p_opt >= .5).mean():.2f}")

# ---------------- F. tabu cost convention (neighbourhood scan charged N/2 or 2N instead of N)
print("\nF. P7 under other tabu cost conventions (pooled at 256 shots, median paired ratio WARM/TABU)")
for k in (0.5, 1.0, 2.0):
    g = df.copy()
    f_ = lambda Y: np.where(np.isfinite(Y.tto.values), 1 + (Y.tto.values - 1) * k, np.inf)
    L = pair_lr(g, "Q-EVO-WARM", "C-TABU", 256, tto_b=f_)
    u = pd.concat([L[L.family != "setpart"].lr, L[L.family == "setpart"].groupby("inst").lr.median()])
    print(f"  scan cost {k:g}N: ratio {2 ** np.median(L.lr):.3f}, WARM fewer in {(L.lr < 0).mean():.2%} of pairs, Wilcoxon p={wilcoxon(u[u != 0]).pvalue:.1e}")

# ---------------- G. restricted mean (mean of samples truncated at the common ceiling) and solved share at that ceiling
PAIRS = [("P1", "Q-EVO-WARM", "Q-FIX-RAMP"), ("P2", "Q-EVO-QAOA", "Q-FIX-RAMP"), ("P3", "Q-EVO-QAOA", "Q-RAND-QAOA"), ("P4", "Q-EVO-FREE", "Q-RAND-FREE"),
         ("P5", "Q-QCE-APCD", "Q-FIX-RAMP"), ("P6", "Q-QCE-AF", "C-UNIF"), ("P7", "Q-EVO-WARM", "C-TABU"), ("P8", "Q-EVO-WARM", "C-GA"), ("P9", "Q-EVO-WARM", "C-SA")]
rowsG = []
for cid, a, b in PAIRS:
    L = pair_lr(df, a, b, 256)
    rowsG.append(dict(cmp=cid, A=a, B=b, pairs=len(L), solved_A=1 - L.cx.mean(), solved_B=1 - L.cy.mean(),
                      rmst_A=L.xa.mean(), rmst_B=L.yb.mean(), rmst_ratio=L.xa.mean() / L.yb.mean(),
                      censored_pairs=int((L.cx | L.cy).sum())))
G = pd.DataFrame(rowsG); G.to_csv("out_V5_G_rmst.csv", index=False)
print("\nG. solved share and restricted mean (samples/2^N, truncated at the common ceiling), 256 shots, all settings pooled")
print(G.round(4).to_string(index=False))

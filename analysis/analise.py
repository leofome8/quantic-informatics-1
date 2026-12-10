import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata
sys.path.insert(0, "code")
import qas_core2 as Q

pd.set_option("display.width", 260); pd.set_option("display.max_rows", 600); pd.set_option("display.max_columns", 40)
K = ["family", "inst", "seed", "arm", "shots", "tag"]
ARMS = Q.ARMS; ORD = {a: i for i, a in enumerate(ARMS)}

def ler(f):
    d = pd.read_csv(f"data/{f}.csv", dtype={"inst": str, "tag": str}); d["tag"] = d.tag.fillna("")
    return d.drop_duplicates(K)

df = pd.concat([ler("confirmatoria"), ler("n_grande")], ignore_index=True)
df["tto"] = df.hit_over_2n.astype(float).fillna(np.inf)
df["tts"] = df.tto * 2.0 ** df.n
df["par"] = df.inst + "#" + df.seed.astype(str)

# ---------- T1 reproduction
PUB = json.load(open("pub.json"))
rep = pd.read_csv("data/reproducao_qce.csv", dtype={"inst": str})
rb = np.random.default_rng(7); lin = []
for (fit, inst, v), g in rep.groupby(["fitness", "inst", "variant"]):
    fin = g.sort_values("run").final.values; ref = float(g.ref.iloc[0])
    boot = ref / np.median(fin[rb.integers(0, len(fin), (5000, 7))], axis=1)
    lo, hi = np.quantile(boot, [.05, .95]); pub = PUB[inst][0 if v == "af" else 1]
    lin.append(dict(fitness=fit, inst=inst, variant=v.upper(), runs=len(fin), R_pub=pub, R7=ref / np.median(fin[:7]),
                    lo=lo, hi=hi, inside=lo - .015 <= pub <= hi + .015, p_pub=float(np.mean(np.abs(boot - pub) <= .015)),
                    succ=100 * float(np.mean(fin - ref <= 1.0)), q=int(inst.split(".")[0]), i=int(inst.split(".")[1])))
T1 = pd.DataFrame(lin).sort_values(["fitness", "variant", "q", "i"])
T1.to_csv("out_T1_reproducao.csv", index=False)
print("=== T1 summary")
print(T1.groupby(["fitness", "variant"]).agg(inside=("inside", "sum"), n=("inside", "count"), succ_med=("succ", "median"), succ_mean=("succ", "mean")))
print(T1.groupby(["fitness", "variant", "q"]).succ.mean().unstack().round(1))

# ---------- T2 TTS
lin = []
for (fam, n, arm, sh), g in df.groupby(["family", "n", "arm", "shots"]):
    t = np.sort(g.tto.values); q = lambda p: float(t[min(len(t) - 1, int(np.floor(p * (len(t) - 1) + 0.5)))])
    lin.append(dict(family=fam, n=n, arm=arm, shots=sh, runs=len(t), med=float(np.median(t)), q1=q(.25), q3=q(.75),
                    before=100 * float(np.mean(t <= 1)), inb=100 * float(np.mean(np.isfinite(t)))))
T2 = pd.DataFrame(lin); T2["o"] = T2.arm.map(ORD); T2 = T2.sort_values(["family", "n", "o", "shots"]).drop(columns="o")
T2.to_csv("out_T2_tts.csv", index=False)

# ---------- T3 tests
PAIRS = [["Q-EVO-WARM", "Q-FIX-RAMP"], ["Q-EVO-QAOA", "Q-FIX-RAMP"], ["Q-EVO-QAOA", "Q-RAND-QAOA"], ["Q-EVO-FREE", "Q-RAND-FREE"],
         ["Q-QCE-APCD", "Q-FIX-RAMP"], ["Q-QCE-AF", "C-UNIF"], ["Q-EVO-WARM", "C-TABU"], ["Q-EVO-WARM", "C-GA"], ["Q-EVO-WARM", "C-SA"]]
CENS = 1e12; res = []
for (fam, n), g in df.groupby(["family", "n"]):
    for sh in sorted(set(g.shots) - {1}):
        for a, b in PAIRS:
            A = g[(g.arm == a) & (g.shots == sh)].set_index("par").tto
            B = g[(g.arm == b) & ((g.shots == sh) | (g.shots == 1))].set_index("par").tto
            A, B = A.align(B, join="inner")
            if len(A) < 5: continue
            x = np.where(np.isfinite(A), A, CENS); y = np.where(np.isfinite(B), B, CENS); d = x - y; nz = d[d != 0]
            p = 1.0 if len(nz) == 0 else wilcoxon(x, y, zero_method="wilcox").pvalue
            rk = rankdata(np.abs(nz)); r = 0.0 if len(nz) == 0 else (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()
            res.append(dict(family=fam, n=n, shots=sh, A=a, B=b, pairs=len(A), medA=float(np.median(A)), medB=float(np.median(B)), p=p, rb=r))
T3 = pd.DataFrame(res); o = np.argsort(T3.p.values); m = len(o); adj = np.empty(m); acc = 0
for k, i in enumerate(o): acc = max(acc, (m - k) * T3.p.values[i]); adj[i] = min(1, acc)
T3["p_holm"] = adj; T3["verdict"] = np.where(T3.p_holm < .05, np.where(T3.rb > 0, "B", "A"), "ns")
T3.to_csv("out_T3_tests.csv", index=False)
print("=== T3 verdict counts (A = first arm fewer samples)", len(T3), "tests")
print(T3.groupby(["A", "B"]).verdict.value_counts().unstack(fill_value=0))
print(T3.groupby(["A", "B", "family"]).verdict.value_counts().unstack(fill_value=0))

# ---------- T4 scaling
lin = []; r2 = np.random.default_rng(0)
for (fam, arm, sh), g in df.groupby(["family", "arm", "shots"]):
    nsv = np.array(sorted(g.n.unique()), float)
    if len(nsv) < 2: continue
    G = [g[g.n == k].tts.values for k in nsv]
    def fit(gs):
        med = np.array([np.median(x) for x in gs]); ok = np.isfinite(med)
        return np.polyfit(nsv[ok], np.log2(med[ok]), 1)[0] if ok.sum() >= 2 else np.nan
    b = fit(G); bs = np.array([fit([x[r2.integers(0, len(x), len(x))] for x in G]) for _ in range(1000)]); bs = bs[np.isfinite(bs)]
    lin.append(dict(family=fam, arm=arm, shots=sh, Ns=",".join(str(int(x)) for x in nsv), b=b,
                    lo=np.quantile(bs, .025) if len(bs) else np.nan, hi=np.quantile(bs, .975) if len(bs) else np.nan))
T4 = pd.DataFrame(lin); T4["o"] = T4.arm.map(ORD); T4 = T4.sort_values(["family", "o", "shots"]).drop(columns="o")
T4.to_csv("out_T4_scaling.csv", index=False)

# ---------- T5 quantumness
qd = df[df.arm.str.startswith("Q-")].copy()
T5 = qd.groupby(["family", "n", "arm", "shots"]).agg(S=("S_half", "median"), S_lt1=("S_half", lambda s: 100 * float(np.mean(s < 1))),
                                                     maxp=("max_prob", "median"), n2q=("n_2q", "median")).reset_index()
T5.to_csv("out_T5_quantum.csv", index=False)

# ---------- T6 ablation
ab = ler("ablacao"); ab["tto"] = ab.hit_over_2n.astype(float).fillna(np.inf)
ref = ab[ab.tag == "ref"].groupby("family").tto.median()
T6 = ab[ab.tag != "ref"].groupby(["family", "arm", "tag"]).tto.median().reset_index(name="med")
T6["ramp"] = T6.family.map(ref); T6["better_than_ramp"] = T6.med < T6.ramp
T6.to_csv("out_T6_ablation.csv", index=False)
print("=== T6 ablation summary")
print(T6.groupby(["family", "arm"]).agg(cfgs=("tag", "count"), best=("med", "min"), worst=("med", "max"), beat_ramp=("better_than_ramp", "sum"), ramp=("ramp", "first")))

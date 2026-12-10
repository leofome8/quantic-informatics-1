import numpy as np, pandas as pd
exec(open("analysis/analise.py").read().split("# ---------- T3")[0].split("df = pd.concat")[0])
df = pd.concat([ler("confirmatoria"), ler("n_grande")], ignore_index=True)
df["tts"] = df.hit_samples.astype(float).where(df.hit_samples.notna(), np.inf)
r2 = np.random.default_rng(0); lin = []
SHOW = ["Q-FIX-RAMP", "Q-FIX-CMA", "Q-EVO-WARM", "Q-EVO-QAOA", "C-EVO", "C-GA", "C-SA", "C-TABU", "C-UNIF"]
for (fam, arm), g in df[df.arm.isin(SHOW) & df.shots.isin([1, 64])].groupby(["family", "arm"]):
    nsv = np.array(sorted(g.n.unique()), float)
    groups = []
    for k in nsv:
        h = g[g.n == k]
        groups.append([x.tts.values for _, x in h.groupby("inst")] if fam == "setpart" else [h.tts.values])
    def fit(gs):
        med = np.array([np.median(np.concatenate(x)) for x in gs]); ok = np.isfinite(med)
        return np.polyfit(nsv[ok], np.log2(med[ok]), 1)[0] if ok.sum() >= 2 else np.nan
    def res(x):
        if len(x) > 1:  # resample instances, then seeds within instance
            pick = r2.integers(0, len(x), len(x)); return [x[i][r2.integers(0, len(x[i]), len(x[i]))] for i in pick]
        v = x[0]; return [v[r2.integers(0, len(v), len(v))]]
    b = fit(groups); bs = np.array([fit([res(x) for x in groups]) for _ in range(1000)]); bs = bs[np.isfinite(bs)]
    lin.append(dict(family=fam, arm=arm, b=b, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
T = pd.DataFrame(lin); T["o"] = T.arm.map({a: i for i, a in enumerate(SHOW)})
print(T.sort_values(["o", "family"]).pivot_table(index="arm", columns="family", values=["b", "lo", "hi"]).round(2).reindex(SHOW).to_string())
T.to_csv("out_C3_scaling_cluster.csv", index=False)

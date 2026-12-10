"""A5: decomposition of the seeded-estimator value E + z0*SE on QCE circuits of set partitioning instances."""
import sys, math, numpy as np, pandas as pd
sys.path.insert(0, "code"); import qas_core2 as Q
Q.load_sp_dir("instances")
z0 = Q.QISKIT_Z0; S = 1024; rng = np.random.default_rng(11); rows = []
for inst in ["8.1", "10.1", "12.1", "14.1"]:
    n = int(inst.split(".")[0]); p = Q.get_problem("setpart", n, 0, inst); E = -p.f
    for v in ["af", "apcd"]:
        psi0 = Q.zero_state(n) if v == "af" else Q.apcd_state(n)
        circs = []
        for c in range(150):                      # mutation chains of random length, as QCE visits them
            g = Q.qce_init(n, rng)
            for _ in range(rng.integers(0, 40)): g = Q.qce_mutate(g, n, rng, v)
            circs.append(g)
        for g in circs:
            pr = np.abs(Q.run_qce(p, g, v, psi0)) ** 2
            m = float(pr @ E); se = math.sqrt(max(float(pr @ (E * E)) - m * m, 0) / S)
            idx = Q.sample(Q.run_qce(p, g, v, psi0), S, rng)
            rows.append(dict(inst=inst, variant=v, E=m, SE=se, det=m + z0 * se, samp=float(E[idx].mean()), maxprob=float(pr.max())))
D = pd.DataFrame(rows)
def flips(g, col):
    e = g.E.values; x = g[col].values; i, j = np.triu_indices(len(e), 1)
    keep = np.abs(e[i] - e[j]) > 1e-9
    return float(np.mean(np.sign(e[i] - e[j])[keep] != np.sign(x[i] - x[j])[keep]))
out = D.groupby(["inst", "variant"]).apply(lambda g: pd.Series(dict(
    SE_median=g.SE.median(), SE_p90=g.SE.quantile(.9), offset_median=z0 * g.SE.median(),
    corr_SE_maxprob=np.corrcoef(g.SE, g.maxprob)[0, 1],
    flips_det=flips(g, "det"), flips_sampled=flips(g, "samp"))), include_groups=False).reset_index()
# what a (1+4) parent gains by keeping the minimum of noisy evaluations: expected min of 4 normals in SE units
mins = np.random.default_rng(0).normal(size=(200000, 4)).min(1).mean()
out["lucky_gain_median"] = -mins * out.SE_median
print(out.round(4).to_string()); print("z0 =", z0, " E[min of 4 N(0,1)] =", mins)
out.to_csv("out_A5_bias.csv", index=False); D.to_csv("out_A5_bias_circuits.csv", index=False)

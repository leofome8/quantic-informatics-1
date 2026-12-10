"""M12: null model for half-chain entropy. For each kept circuit (256 shots, N<=16) draw random circuits from the same
grammar (i) with the same number of gates and two-qubit gates, (ii) with the same number of gates and the grammar's own
two-qubit share."""
import sys, math, numpy as np, pandas as pd
sys.path.insert(0, "code"); import qas_core2 as Q
Q.load_sp_dir("instances")
d = pd.read_csv("data/confirmatoria.csv", dtype={"inst": str})
d = d[d.arm.isin(["Q-EVO-FREE", "Q-QCE-AF", "Q-QCE-APCD"]) & (d.shots == 256)]
rng = np.random.default_rng(12); rows = []
def rgate(kind, n, two):
    if kind == "free":
        if two:
            i, j = rng.choice(n, 2, replace=False)
            return ("cx", int(i), int(j)) if rng.random() < .5 else ("zz", int(i), int(j), float(rng.uniform(-math.pi, math.pi)))
        return (str(rng.choice(["rx", "ry", "rz"], p=[.417, .417, .166])), int(rng.integers(n)), float(rng.uniform(-math.pi, math.pi)))
    if two:
        a = int(rng.integers(n)); b = int(rng.choice([q for q in range(n) if q != a]))
        return (str(rng.choice(Q.QCE_DOUBLE)), a, b, float(rng.uniform(0, 2 * math.pi)))
    return (str(rng.choice(Q.qce_single_set(kind))), int(rng.integers(n)), float(rng.uniform(0, 2 * math.pi)))
for _, r in d.iterrows():
    p = Q.get_problem(r.family, int(r.n), int(r.seed), r.inst if r.family == "setpart" else None)
    n = p.n; kind = {"Q-EVO-FREE": "free", "Q-QCE-AF": "af", "Q-QCE-APCD": "apcd"}[r.arm]
    n2 = int(r.n_2q); npar = int(r.n_params)
    if kind == "free":
        nzz = rng.binomial(n2, .5); n1 = max(npar - nzz, 0); total = n1 + n2
    else:
        n1 = npar - n2; total = npar
    psi0 = Q.zero_state(n) if kind != "apcd" else Q.apcd_state(n)
    share = .4 if kind == "free" else .5
    out = dict(family=r.family, n=n, arm=r.arm, S_kept=r.S_half, gates=total, n2=n2)
    for lab, nn2 in [("null_same2q", n2), ("null_samelen", rng.binomial(total, share))]:
        two = [True] * nn2 + [False] * max(total - nn2, 0); rng.shuffle(two)
        g = [rgate(kind, n, t) for t in two]
        out[lab] = Q.half_cut_entropy(Q.run_gates(p, g, psi0.copy()), n)
    rows.append(out)
D = pd.DataFrame(rows); D.to_csv("out_A7_entropy_null.csv", index=False)
S = D.groupby("arm").agg(runs=("S_kept", "size"), gates_med=("gates", "median"), n2_med=("n2", "median"),
                         kept_lt1=("S_kept", lambda x: 100 * (x < 1).mean()), same2q_lt1=("null_same2q", lambda x: 100 * (x < 1).mean()),
                         samelen_lt1=("null_samelen", lambda x: 100 * (x < 1).mean()),
                         kept_med=("S_kept", "median"), same2q_med=("null_same2q", "median"), samelen_med=("null_samelen", "median"))
print(S.round(2).to_string()); S.to_csv("out_A7_entropy_null_summary.csv")

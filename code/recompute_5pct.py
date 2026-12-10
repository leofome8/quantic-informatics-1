"""Recompute a uniform random 5% of the confirmatory cells on a second machine and compare bit for bit."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "code")
import qas_core3 as Q
Q.load_sp_dir("instances")
from multiprocessing import Pool
cfg = json.load(open("config/frozen_config.json"))["cfg"]
d = pd.concat([pd.read_csv("data/confirmatoria.csv", dtype={"inst": str}),
               pd.read_csv("data/n_grande.csv", dtype={"inst": str})], ignore_index=True)
s = d.sample(frac=0.05, random_state=7)
s = s[s.secs <= 300]
COLS = ["used", "hit_samples", "final_ratio", "p_opt", "max_prob", "exp_ratio", "S_half", "n_2q", "n_params"]
def job(r):
    r = dict(r)
    fam = r["family"]; inst = r["inst"] if fam == "setpart" else None
    import os; os.chdir("code")
    row = Q.run_cell(fam, int(r["n"]), int(r["seed"]), r["arm"], int(r["shots"]) if r["arm"].startswith("Q-") else 1,
                     r["budget"] / 2 ** int(r["n"]), cfg=cfg, inst=inst)
    out = {k: r[k] for k in ["family", "inst", "n", "seed", "arm", "shots"]}
    for c in COLS:
        a, b = r.get(c), row.get(c)
        a = np.nan if a is None else float(a); b = np.nan if b is None else float(b)
        out[c + "_orig"], out[c + "_new"] = a, b
    return out
if __name__ == "__main__":
    with Pool(2) as P:
        res = []
        for i, o in enumerate(P.imap_unordered(job, [r for _, r in s.iterrows()], chunksize=1)):
            res.append(o)
            if i % 25 == 0: pd.DataFrame(res).to_csv("extra/recomp_5pct.csv", index=False); print(i, flush=True)
    pd.DataFrame(res).to_csv("extra/recomp_5pct.csv", index=False); print("done", len(res))

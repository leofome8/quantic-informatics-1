"""Extend the classical tuning grids beyond the edges hit in the frozen tuning (SA temperatures, tabu restart),
same instances, same criterion; then rerun the confirmatory cells of an arm only if its choice changes."""
import sys, os, json, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd, qas_core3 as Q
from multiprocessing import Pool
Q.load_sp_dir("instances")
FAMS = ["maxcut3", "sk", "setpart"]
FROZEN = json.load(open("config/frozen_config.json"))["cfg"]
def cells(fam):
    if fam == "setpart":
        return [(fam, None, s, i) for i in sorted(Q.SP_TEXT) if i.split(".")[0] in ("8", "10") for s in (100, 101, 102)]
    return [(fam, n, s, None) for n in (12, 14) for s in range(100, 110)]
GRIDS = {
    "C-SA": [dict(sa_t0=a, sa_t1=b) for a in [0.0625, 0.125, 0.25, 0.5] for b in [0.001, 0.0025, 0.005, 0.01]],
    "C-TABU": [dict(tabu_tenure_frac=a, tabu_restart_mult=b) for a in [0.1, 0.25, 0.5] for b in [0.125, 0.25, 0.5, 1]],
}
def cfg_for(fam, over):
    c = json.loads(json.dumps(FROZEN))
    for k, v in over.items():
        c[k][fam] = v
    return c
def job(a):
    arm, ci, over, (fam, n, s, inst) = a
    r = Q.run_cell(fam, n, s, arm, 64, 16, cfg=cfg_for(fam, over), inst=inst, stop_at_opt=True)
    return dict(arm=arm, cfg_i=ci, family=fam, n=r["n"], seed=s, inst=r["inst"], tto=r["hit_over_2n"])
def conf_job(a):
    fam, n, s, inst, arm, cfg, bm = a
    r = Q.run_cell(fam, n, s, arm, 1, bm, cfg=cfg, inst=inst, stop_at_opt=True, tag="grid_ext")
    return r
if __name__ == "__main__":
    t = time.time()
    jobs = [(arm, ci, over, c) for arm, g in GRIDS.items() for ci, over in enumerate(g) for fam in FAMS for c in cells(fam)]
    with Pool(2) as p:
        rows = p.map(job, jobs, chunksize=4)
    df = pd.DataFrame(rows); df.to_csv("extra/tuning_ext_raw.csv", index=False)
    df["tto"] = df.tto.fillna(np.inf)
    S = df.groupby(["arm", "cfg_i", "family"]).tto.median().unstack("family")
    S.to_csv("extra/tuning_ext_summary.csv"); print(S.round(5).to_string())
    new = {}
    for arm, g in GRIDS.items():
        for fam in FAMS:
            ci = int(S.loc[arm][fam].idxmin()); over = g[ci]
            old = {k: FROZEN[k][fam] for k in over}
            # ties: keep the frozen value when it is among the best
            best = S.loc[arm][fam].min()
            for cj, o in enumerate(g):
                if o == old and S.loc[arm][fam].iloc[cj] == best:
                    over = o
            new[(arm, fam)] = over
            print(arm, fam, "frozen", old, "extended choice", over, "median", best)
    json.dump({f"{a}|{f}": v for (a, f), v in new.items()}, open("extra/tuning_ext_choice.json", "w"), indent=1)
    # rerun confirmatory cells where the choice changed
    conf = pd.concat([pd.read_csv("data/confirmatoria.csv", dtype={"inst": str}),
                      pd.read_csv("data/n_grande.csv", dtype={"inst": str})])
    J = []
    for (arm, fam), over in new.items():
        if all(FROZEN[k][fam] == v for k, v in over.items()):
            continue
        cfg = cfg_for(fam, over)
        for _, r in conf[(conf.arm == arm) & (conf.family == fam)].iterrows():
            J.append((fam, int(r.n), int(r.seed), r.inst if fam == "setpart" else None, arm, cfg, r.budget / 2 ** int(r.n)))
    print("confirmatory cells to rerun:", len(J))
    if J:
        with Pool(2) as p:
            R = p.map(conf_job, J, chunksize=4)
        pd.DataFrame(R).to_csv("extra/confirmatoria_grid_ext.csv", index=False)
    print("secs", time.time() - t)

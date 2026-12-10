import sys, os, json, itertools, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, qas_core2 as Q
from multiprocessing import Pool
Q.load_sp_dir('instances')
FAMS = ['maxcut3', 'sk', 'setpart']
def cells(fam):
    if fam == 'setpart':
        return [(fam, int(i.split('.')[0]), s, i) for i in sorted(Q.SP_TEXT) if i.split('.')[0] in ('8', '10') for s in (100, 101, 102)]
    return [(fam, n, s, None) for n in (12, 14) for s in range(100, 110)]
GRIDS = {
    'Q-FIX-RAMP': [{'ramp_delta': {f: d for f in FAMS}} for d in [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 1.75, 2.0]],
    'C-SA': [{'sa_t0': {f: a for f in FAMS}, 'sa_t1': {f: b for f in FAMS}} for a in [0.5, 1, 2, 4] for b in [0.01, 0.05, 0.2]],
    'C-TABU': [{'tabu_tenure_frac': {f: a for f in FAMS}, 'tabu_restart_mult': {f: b for f in FAMS}} for a in [0.1, 0.25, 0.5] for b in [1, 4, 16, 64]],
    'C-GA': [{'ga_mu': {f: m for f in FAMS}, 'ga_pc': {f: pc for f in FAMS}} for m in [8, 16, 32, 64] for pc in [0.5, 0.8, 1.0]],
}
def job(a):
    arm, ci, cfg, (fam, n, s, inst) = a
    r = Q.run_cell(fam, n, s, arm, 64, 16, cfg=cfg, inst=inst, stop_at_opt=True)
    return dict(arm=arm, cfg_i=ci, family=fam, n=r['n'], seed=s, inst=r['inst'], tto=r['hit_over_2n'])
if __name__ == '__main__':
    jobs = [(arm, ci, cfg, c) for arm, grid in GRIDS.items() for ci, cfg in enumerate(grid) for fam in FAMS for c in cells(fam)]
    t = time.time()
    with Pool(2) as p:
        rows = p.map(job, jobs, chunksize=8)
    df = pd.DataFrame(rows); df.to_csv('tuning_raw.csv', index=False)
    df['tto'] = df.tto.fillna(np.inf)
    summ = df.groupby(['arm', 'cfg_i', 'family']).tto.median().unstack('family')
    summ.to_csv('tuning_summary.csv')
    print(summ.round(4).to_string())
    frozen = {k: (dict(v) if isinstance(v, dict) else v) for k, v in Q.DEFAULT_CFG.items()}
    chosen = {}
    for arm, grid in GRIDS.items():
        s = summ.loc[arm]
        chosen[arm] = {}
        for fam in FAMS:
            ci = int(s[fam].idxmin()); chosen[arm][fam] = ci
            for k, v in grid[ci].items():
                frozen[k][fam] = v[fam]
    blob = json.dumps(frozen, sort_keys=True)
    out = {'cfg': frozen, 'chosen_index': chosen, 'sha256': hashlib.sha256(blob.encode()).hexdigest(),
           'tuning_protocol': '12 configurations per method; tuning instances: maxcut3/sk N=12,14 seeds 100-109; setpart 8.x and 10.x seeds 100-102; criterion median samples-to-optimum/2^N at 64 shots, budget 16*2^N, stop at optimum',
           'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(out, open('frozen_config.json', 'w'), indent=1, sort_keys=True)
    print(json.dumps(out, indent=1)); print('secs', time.time() - t)

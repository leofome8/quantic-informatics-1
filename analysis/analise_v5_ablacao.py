"""v5 architecture ablation: fixed budget, kept-circuit probability of the optimum, instance as the unit."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
K=["family","inst","seed","arm","shots","tag"]
o=pd.read_csv('v3/orcamento_fixo.csv',dtype={'inst':str,'tag':str}).drop_duplicates(K)
o['bm']=o.tag.str.replace('fixo','').astype(float)
a=pd.read_csv('v5/ablacao.csv',dtype={'inst':str,'tag':str}).drop_duplicates(['family','inst','seed','arm','tag','bm'])
n18=pd.read_csv('v5/n18.csv',dtype={'inst':str,'tag':str})
cols=['family','inst','n','seed','arm','bm','p_opt','exp_ratio','n_2q','S_max']
X=pd.concat([o[cols[:-1]],a[cols],n18[cols]],ignore_index=True)
X['unit']=np.where(X.family=='setpart',X.inst,X.family+'#'+X.seed.astype(str))
def cmp(A,B,fam,n,bm,m='p_opt'):
    x=X[(X.arm==A)&(X.family==fam)&(X.n==n)&(X.bm==bm)].set_index(['inst','seed'])
    y=X[(X.arm==B)&(X.family==fam)&(X.n==n)&(X.bm==bm)].set_index(['inst','seed'])
    x,y=x.align(y,join='inner',axis=0)
    if len(x)<5: return None
    d=(np.log2(x[m].clip(lower=1e-12))-np.log2(y[m].clip(lower=1e-12))) if m=='p_opt' else x[m]-y[m]
    u=pd.DataFrame({'d':d.values,'unit':x.unit.values}).groupby('unit').d.median()
    p=wilcoxon(u[u!=0]).pvalue if (u!=0).sum()>=6 else np.nan
    med=np.median(d.values)
    return dict(A=A,B=B,family=fam,n=n,bm=bm,pairs=len(x),units=len(u),ratio=2**med if m=='p_opt' else med,
                A_better=(u>0).mean(),p=p,medA=x[m].median(),medB=y[m].median())
R=[]
SET=[(f,n) for f in ['maxcut3','sk'] for n in (12,14,16,18)]+[('setpart',12),('setpart',14)]
PAIRS=[('Q-FIX-RAMP-P6','Q-FIX-RAMP'),('Q-FIX-RAMP-P6','Q-EVO-WARM'),('Q-FIX-RAMP-P6','Q-FIX-CMA'),
       ('Q-EVO-WARM-ANG','Q-EVO-WARM'),('Q-FIX-CMA-RAMP','Q-FIX-CMA'),('Q-FIX-CMA-RAMP','Q-EVO-WARM'),
       ('Q-EVO-WARM+CMA','Q-EVO-WARM'),('Q-EVO-WARM+CMA','Q-FIX-CMA'),('Q-EVO-QAOA+CMA','Q-EVO-QAOA'),('Q-EVO-QAOA+CMA','Q-FIX-RAMP'),
       ('Q-EVO-WARM','Q-FIX-CMA')]
for f,n in SET:
    for bm in (0.0625,0.25,1,4):
        for A,B in PAIRS:
            r=cmp(A,B,f,n,bm)
            if r: R.append(r)
R=pd.DataFrame(R)
# Holm within each comparison
def holm(p):
    p=np.asarray(p,float); o_=np.argsort(np.where(np.isnan(p),2,p)); m=np.sum(~np.isnan(p)); adj=np.full(len(p),np.nan); run=0
    for k,i in enumerate(o_):
        if np.isnan(p[i]): continue
        run=max(run,min(1,(m-k)*p[i])); adj[i]=run
    return adj
R['p_holm']=R.groupby(['A','B']).p.transform(lambda s: pd.Series(holm(s.values),index=s.index))
R.to_csv('out_V5_ablation.csv',index=False)
big=R[R.bm==R.groupby(['family','n']).bm.transform('max')]
pd.set_option('display.width',250)
for (A,B),g in R.groupby(['A','B'],sort=False):
    s=g; print(f"\n{A} vs {B}: settings {len(s)}, A higher sig {((s.p_holm<.05)&(s.ratio>1)).sum()}, B higher sig {((s.p_holm<.05)&(s.ratio<1)).sum()}")
    print(big[(big.A==A)&(big.B==B)][['family','n','bm','units','medA','medB','ratio','A_better','p_holm']].assign(medA=lambda d:100*d.medA,medB=lambda d:100*d.medB).round(3).to_string(index=False))

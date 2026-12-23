from common import *
from cases import amini
from probe_small_engine import simulate, A_BUDGET, rate
import pandas as pd

def simpler(a,b,m,stream):
    rng=np.random.default_rng(np.random.SeedSequence((a.seed,1000+stream,2000+A_BUDGET.index(b))))
    K=len(a.ids);B=b*a.unit
    n=np.zeros(K,int);s=n.copy();times=np.zeros(K)
    cost=np.zeros(K);active=np.ones(K,bool);u=0.
    def score(i):return rate(n[i],s[i],'95')/(cost[i]/n[i] if n[i] else a.means[0])
    while u<B and active.any():
        ix=np.flatnonzero(active)
        if m!='direct95':
            pure=ix[n[ix]==s[ix]]
            if len(pure):ix=pure
            if m=='stay' and len(pure):
                seq=ix[n[ix]>0]
                if len(seq):assert len(seq)==1;ix=seq
        scores=np.array([score(i) for i in ix]);ties=ix[scores>=scores.max()-1e-12]
        i=ties[rng.integers(len(ties))] if len(ties)>1 else ties[0]
        t=n[i];y=int(a.yy[i][t]);duration=a.cc[i][t];n[i]+=1;s[i]+=y;cost[i]+=duration;u+=duration
        if s[i]>=boundary(len(a.yy[i]))[n[i]]:times[i]=u;active[i]=False
        if n[i]==len(a.yy[i]):active[i]=False
    return dict(times=times,n=n,s=s,diagnostics=dict(used=u))
def run():
    hist={(int(r['seed']),float(r['budget']),int(r['stream']),r['method']):r for r in rows(RECORDS/'driving/runs.csv') if r['reserved']=='0' and int(r['stream'])>=0}
    out=[];checks=0
    for seed in SEEDS:
        unit=amini(seed,False).unit
        for setting in ['base','first10','collision']:
            a=amini(seed,False,setting);a.unit=unit
            pos=np.array([v.mean()>.30 for v in a.yy]);always=np.array([v.mean()==1 for v in a.yy])
            for budget in A_BUDGET:
                for st in range(20,52):
                    for m in ['plan95','direct95','defer95','clean','stay','plan95_limit','defer95_limit']:
                        mode='feasible' if m.endswith('_limit') else 'base'
                        if m in ['clean','stay']:z=simpler(a,budget,m,st)
                        else:z=simulate(a,budget,m.split('_')[0],'orig',.30,.05,mode,tie_stream=st)
                        t=z['times'];n=z['n'];s=z['s'];ok=t>0;ids=' '.join(np.array(a.ids)[ok])
                        if setting=='base' and m in ['plan95','direct95','defer95']:
                            h=hist[seed,budget,st,m]
                            assert ids==h['ids'] and (ok&pos).sum()==int(h['tp']) and (ok&(t<=budget*unit)&pos).sum()==int(h['ontime'])
                            checks+=1
                            if m=='direct95':
                                other=simpler(a,budget,m,st)
                                assert np.array_equal(n,other['n']) and np.allclose(t,other['times'])
                        out.append(dict(setting=setting,seed=seed,budget=budget,stream=st,method=m,tp=(ok&pos).sum(),fp=(ok&~pos).sum(),
                           ontime=(ok&pos&(t<=budget*unit)).sum(),third=int((ok&(t<=budget*unit)).sum()>=3),
                           always=(ok&always).sum(),inter=(ok&~always&pos).sum(),nine=(ok&(n==9)&(s==9)).sum(),overrun_fraction=max(0,z['diagnostics']['used']-budget*unit)/(budget*unit),ids=ids))
    assert checks==3456
    print('Matched checks:',checks)
    save(OUT/'routes/review_runs.csv',out)
def summary():
    x=pd.read_csv(OUT/'routes/review_runs.csv')
    assert len(x)==24192
    print('fp',x.fp.sum())
    fields=['tp','ontime','third','always','inter','nine','overrun_fraction']
    y=x.groupby(['setting','budget','method','seed'])[fields].mean().reset_index()
    out=[]
    ix=np.random.default_rng(20261220).integers(12,size=(10000,12))
    for (setting,b),g in y.groupby(['setting','budget']):
        v=g.pivot(index='seed',columns='method',values='tp')
        for m,z in g.groupby('method'):
            target='plan95_limit' if m.endswith('_limit') else 'plan95'
            d=(v[target]-v[m]).values;lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
            out.append(dict(setting=setting,budget=b,method=m,**z[fields].mean().to_dict(),comparison=target,delta=d.mean(),low=lo,high=hi))
    save(OUT/'routes/review_summary.csv',out)
    q=pd.DataFrame(out)
    print(q.query("setting=='base' or budget==.1").round(3).to_string(index=False))
    h=x[(x.setting=='base')&(x.budget==.10)].copy()
    h['ids']=h.ids.str.split()
    r=h.explode('ids').groupby(['ids','method']).size().unstack().fillna(0)/384
    r.to_csv(OUT/'routes/route_counts.csv')
    print(r.round(3).to_string())
if __name__=='__main__':
    if '--audit' not in sys.argv:run()
    summary()

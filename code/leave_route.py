"""Exploratory complete leave-one-route-out at the existing 10% workload, after checking attribution."""
from probe import *
from cases import Case
from concurrent.futures import ProcessPoolExecutor
def job(sd):
    a=amini(sd,False)
    out=[]
    for j,rid in enumerate(a.ids):
        ids=a.ids[:j]+a.ids[j+1:];yy=a.yy[:j]+a.yy[j+1:];cc=a.cc[:j]+a.cc[j+1:]
        y=np.concatenate(yy);c=np.concatenate(cc)
        means=(c.mean(),c[y==1].mean(),c[y==0].mean())
        sub=Case(a.project,sd,False,ids,yy,cc,np.array([]),0.,a.unit,means,[])
        positive=np.array([v.mean()>.3 for v in yy])
        for stream in range(20,52):
            rec=dict(seed=sd,removed=rid,stream=stream)
            for m in ['plan95','defer95']:
                z=simulate(sub,.1,m,'orig',.30,.05,'base',tie_stream=stream)
                t=z['times']
                assert not np.any((t>0)&~positive)
                rec[m]=int((t>0).sum())
                rec[m+'_third']=int(((t>0)&(t<=.1*a.unit)).sum()>=3)
            out.append(rec)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs=[r for block in pool.map(job,SEEDS) for r in block]
    assert len(runs)==12*36*32
    save(OUT/'routes/loo_runs.csv',runs)
    x=pd.DataFrame(runs).groupby(['removed','seed']).mean().reset_index()
    vals=[]
    ind=np.random.default_rng(20261220).integers(12,size=(10000,12))
    for r,g in x.groupby('removed'):
        d=g.plan95-g.defer95
        lo,hi=np.quantile(d.values[ind].mean(axis=1),[.025,.975])
        vals.append(dict(removed=r,planner=g.plan95.mean(),defer=g.defer95.mean(),delta=d.mean(),lo=lo,hi=hi,
                     third_plan=g.plan95_third.mean(),third_defer=g.defer95_third.mean()))
    save(OUT/'routes/loo_summary.csv',vals)
    q=pd.DataFrame(vals).sort_values('delta')
    print(q.head(6).round(4).to_string(index=False));print(q.tail(3).round(4).to_string(index=False))
    print((q.delta>0).sum(),(q.lo>0).sum())

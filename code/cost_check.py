import statistics,json,hashlib
from common import *
from cases import amini,Case
from probe_small_engine import simulate,projection,A_BUDGET

def main():
    checks=[];traces=[];stats=[]
    hist={(int(r['seed']),float(r['budget']),int(r['stream']),r['method']):r for r in rows(RECORDS/'driving/runs.csv') if int(r['stream'])>=0 and r['reserved']=='0'}
    raw=rows(DATA/'ds_transfuser.csv')
    base=sum(float(r['duration']) for r in raw)/500
    assert projection(0,0,.95,.3,.05,'orig',0)==10 and projection(1,1,math.sqrt(.95),.3,.05,'orig',0)==8
    cutd=math.sqrt(.95)/.95;cutp=10/8
    demo=[]
    for r in raw:
        if r['route_id']=='RouteScenario_33':
            cost=float(r['duration'])/base
            demo.append(dict(raw_index=r[''],relative_cost=cost,beats_new_direct=int(cost<cutd),beats_new_planner=int(cost<cutp)))
    save(OUT/'routes/route33_costs.csv',demo)
    for sd in SEEDS:
        a=amini(sd,False);i=a.ids.index('RouteScenario_33');avg=a.means[0]
        norm=Case(a.project,a.seed,False,a.ids,a.yy,[c/avg for c in a.cc],a.cold,0.,a.unit/avg,tuple(c/avg for c in a.means),[])
        assert np.all(a.yy[i]==1) and abs(norm.unit-500)<1e-9
        for b in A_BUDGET:
            for st in range(20,52):
                for m in ('plan95','direct95','defer95'):
                    z,w=[simulate(g,b,m,'orig',.30,.05,'base',tie_stream=st) for g in (a,norm)]
                    h=hist[sd,b,st,m]
                    assert h['ids'].split()==list(np.array(a.ids)[z['times']>0])
                    assert h['ids'].split()==list(np.array(a.ids)[w['times']>0])
                    assert z['path']==w['path'] and np.allclose(z['times']/avg,w['times'])
                    assert math.isclose(z['diagnostics']['used']/avg,w['diagnostics']['used'],rel_tol=1e-11)
                    n=z['n'];d=z['diagnostics'];t=z['times'];s=z['s'];path=z['path'];y=a.yy
                    present=i in path;first=path.index(i) if present else None
                    start=(first==0)
                    v=np.sort(t[t>0]);budget=d['B']
                    rec=dict(seed=sd,budget=b,stream=st,method=m,draws=len(path),matched=int(z['path']==w['path']),
                       confirmations=len(v),on_time=int(((t>0)&(t<=budget)).sum()),third_by_budget=int(len(v)>=3 and v[2]<=budget),
                       capped_third_fraction=min(v[2]/budget if len(v)>2 else 1.,1.),overrun_fraction=d['overtime']/budget,
                       full_pass_fraction=sum(c[0] for c in a.cc)/budget,tried=(n>0).sum(),tried33=int(present),
                       first33=int(start),confirmed33=int(t[i]>0),rerun33=int(present and first+1<len(path) and path[first+1]==i),
                       cost33=norm.cc[i][0],pure9=int(((n==9)&(s==9)&(t>0)).sum()))
                    checks.append(rec)
                    if start and b==.1:
                        assert (path[1]==i)==(norm.cc[i][0]<(cutp if m=='plan95' else cutd))
                        traces.append(dict(**rec,path=' '.join(str(int(a.ids[j].split('_')[1])) for j in path),
                           source_index=a.records[i][0]['raw_index'],first9_cost_fraction=sum(a.cc[i][:9])/budget))
    save(OUT/'routes/cost_invariance.csv',checks);save(OUT/'routes/first33.csv',traces)
    import pandas as pd
    x=pd.DataFrame(checks)
    print('same paths and confirmations',len(x),'draws',x.draws.sum())
    print(x[x.budget==.1].groupby('method').mean().round(5).T.to_string())
    print('First action route33',pd.DataFrame(traces).groupby('method')[['first33','rerun33','confirmed33']].sum())
    print('cuts',cutd,cutp,sum(i['beats_new_direct'] for i in demo),sum(i['beats_new_planner'] for i in demo))
    print('one example',traces[0]['path'][:130],traces[0]['source_index'])
if __name__=='__main__':main()

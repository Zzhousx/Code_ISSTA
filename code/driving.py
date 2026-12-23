from common import *
from cases import amini,route_data
from probe_small_engine import simulate,A_BUDGET
import pandas as pd
def routes(seed,reserve=False):
    a=amini(seed,False)
    later=[]
    for i,rid in enumerate(a.ids):
        rid_rows=route_data()[rid]
        last=rid_rows[-1]
        later.append(int(last['outcome']))
        if reserve:
            mask=np.array([r['repetition_id']!=last['repetition_id'] for r in a.records[i]])
            assert mask.sum()==len(mask)-1
            a.yy[i]=a.yy[i][mask];a.cc[i]=a.cc[i][mask]
    if reserve:
        c=np.concatenate(a.cc);y=np.concatenate(a.yy)
        assert len(c)==464
        a.means=(c.mean(),c[y==1].mean(),c[y==0].mean())
        # The fixed budget stays at the full-record values for a matched time comparison.
        a.records=[]
    return a,np.array(later)
def main():
    hist={(int(r['seed']),float(r['budget']),int(r['stream']),r['method']):r for r in rows(ROOT/'runs/probe_runs.csv') if r['project']=='Amini'}
    out=[]
    for reserve in [False,True]:
        for sd in SEEDS:
            a,later=routes(sd,reserve)
            pos=np.array([np.mean(y)>.30 for y in a.yy])
            for b in A_BUDGET:
                for stream in [-1,*range(20,52)]:
                    for m in ['plan95','direct95','defer95','planOne']:
                        z=simulate(a,b,m,'orig',.30,.05,'base',tie_stream=None if stream<0 else stream)
                        t=z['times'];d=z['diagnostics'];B=d['B'];ok=t>0;v=np.sort(t[ok]);tp=ok&pos
                        if not reserve:
                            h=hist[sd,b,stream,m]
                            assert int(h['tp'])==tp.sum() and int(h['steps'])==sum(z['n'])
                            assert set(h['ids'].split())==set(np.array(a.ids)[ok]) and math.isclose(float(h['used']),d['used'])
                        seen=set();cov=0.;n=np.zeros(36,int);clock=0.
                        for i in z['path']:
                            clock+=a.cc[i][n[i]];n[i]+=1
                            seen.add(i)
                            if len(seen)==36:
                                cov=clock;break
                        out.append(dict(reserved=int(reserve),seed=sd,budget=b,method=m,stream=stream,B=B,
                           first_pass_fraction=sum(c[0] for c in a.cc)/B,tp=tp.sum(),fp=(ok&~pos).sum(),
                           ontime=(tp&(t<=B)).sum(),third_soft=int(len(v)>=3),third_by_deadline=int(len(v)>=3 and v[2]<=B),
                           capped_third_fraction=min(v[2] if len(v)>=3 else B,B)/B,covered=int(cov>0),distinct=sum(z['n']>0),
                           after_coverage=int((t>cov).sum()) if cov else 0,
                           repeat_fail=int(later[ok].sum()) if reserve else '',ids=' '.join(np.array(a.ids)[ok])))
    save(OUT/'driving/runs.csv',out)
    x=pd.DataFrame(out);x['repeat_fail']=pd.to_numeric(x['repeat_fail'])
    x['ties']=np.where(x.stream<0,'original','common')
    metrics=['tp','fp','ontime','third_soft','third_by_deadline','capped_third_fraction','covered','distinct','after_coverage','repeat_fail']
    y=x.groupby(['reserved','ties','budget','seed','method'])[metrics].mean().reset_index()
    s=y.groupby(['reserved','ties','budget','method'])[metrics].mean().reset_index()
    s.to_csv(OUT/'driving/summary.csv',index=False)
    ix=np.random.default_rng(20261220).integers(12,size=(10000,12))
    result=[]
    for (res,ties,b),g in y.groupby(['reserved','ties','budget']):
        for var in metrics:
            if var=='repeat_fail' and not res:continue
            v=g.pivot(index='seed',columns='method',values=var)
            for other in ['direct95','defer95','planOne']:
                diff=(v.plan95-v[other]).values
                lo,hi=np.quantile(diff[ix].mean(axis=1),[.025,.975])
                result.append(dict(reserved=res,ties=ties,budget=b,metric=var,other=other,plan=v.plan95.mean(),control=v[other].mean(),delta=diff.mean(),lo=lo,hi=hi))
    save(OUT/'driving/differences.csv',result)
    print('full first pass',x[(x.reserved==0)&(x.budget==.10)].first_pass_fraction.mean(),'fraction of 10% budget')
    print(s[s.budget==.1].round(3).to_string(index=False))
    print(pd.DataFrame(result).query('budget==0.1 and other=="defer95" and metric in ["tp","ontime","capped_third_fraction"]').round(3).to_string(index=False))
if __name__=='__main__':main()

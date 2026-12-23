from common import *
from cases import Case
import probe_small_engine as sim
import pandas as pd
import random,json
def tasks():
    return [dict(j,target=int(j['target']),predecessor=int(j['predecessor'])) for j in rows(DATA/'actions.csv')]
O=OUT/'live'
O.mkdir(exist_ok=True,parents=True)
budgets=(.5,1.,2.,4.,6.,9.)
methods=BASE+['defer95','defer50','deferMean','planOne','RerunK-10','APGAI','SH']

def validate():
    jobs=tasks()
    x=pd.read_csv((Path(sys.argv[1]) if len(sys.argv)>1 else RECORDS/'live/runs.csv'),keep_default_na=False)
    assert len(x)==840 and x.position.tolist()==list(range(840))
    for b in range(1,21):
        order=jobs.copy()
        random.Random(61000+b).shuffle(order)
        g=x.loc[x.block==b]
        assert len(g)==42
        for r,j in zip(g.to_dict('records'),order):
            assert r['phase']==('replay' if b<=15 else 'holdout')
            assert all(r[k]==v for k,v in j.items())
            traces=json.loads(r['trace'])
            want=[(n,p) for n in [j['prefix'],j['nodeid']] if n for p in ['setup','call','teardown']]
            assert [(a[0],a[1]) for a in traces]==want
            assert all(t[2]=='passed' for t in traces[:-2]+traces[-1:])
            assert traces[-2][2]==['passed','failed'][r['y']]
            assert r['wall_s']>r['pytest_s'] and np.isclose(r['pytest_s'],r['target_s']+r['prefix_s'])
    x['part']=np.select([x.block==1,x.block<=15],['initial','replay'],default='holdout')
    def stats(keys):
        return x.groupby(keys,sort=False).agg(n=('y','size'),failures=('y','sum'),wall_med=('wall_s','median'),wall_sum=('wall_s','sum'),
            target_med=('target_s','median'),prefix_med=('prefix_s','median'),pytest_med=('pytest_s','median')).reset_index()
    stats(['project','target','group','condition','nodeid','prefix','part']).to_csv(O/'targets.csv',index=False)
    stats(['project','group','condition','part']).to_csv(O/'blocks.csv',index=False)
    summary=stats(['project','group','condition'])
    summary.to_csv(O/'conditions.csv',index=False)
    print(summary.round(5).to_string(index=False))
    return x

def run(x):
    sim.A_BUDGET=budgets
    out=[];req=boundary(14)
    assert next(i for i in range(1,15) if req[i]<=i)==9
    for (p,cond),g in x.groupby(['project','condition']):
        ids=sorted(g.target.unique())
        unit=g[g.block==1].wall_s.sum()
        c0=unit/len(ids);ys=[];cs=[];later=[]
        for i in ids:
            v=g[g.target==i].sort_values('block')
            assert v.block.tolist()==list(range(1,21))
            ys.append(v.y.to_numpy()[1:15]);cs.append(v.wall_s.to_numpy()[1:15])
            later.append(v.y.to_numpy()[15:].sum())
        a=Case(p,2000,False,ids,ys,cs,np.empty(0),0.,unit,(c0,)*3,[])
        for b in budgets:
            for stream in range(20,52):
                for m in methods:
                    z=sim.simulate(a,b,m,'orig',.30,.05,'base',tie_stream=stream)
                    done=z['times']>0; d=z['diagnostics'];n=z['n']
                    assert np.all(n<=14) and np.array_equal(z['s']>=req[n],done)
                    seen=np.zeros(len(ids),int);t=0.;crossed=set()
                    for i in z['path']:
                        assert t<d['B'] and i not in crossed
                        t+=cs[i][seen[i]];seen[i]+=1
                        if ys[i][:seen[i]].sum()>=req[seen[i]]:
                            crossed.add(i)
                            assert np.isclose(t,z['times'][i])
                    assert np.array_equal(seen,n) and crossed==set(np.flatnonzero(done))
                    assert np.isclose(t,d['used']) and (t>=d['B'] or np.all(done|(seen==14)))
                    out.append(dict(project=p,condition=cond,budget=b,method=m,stream=stream,P=unit,B=d['B'],used=t,
                        n_exec=sum(n),confirmed=sum(done),ontime=sum(done&(z['times']<=d['B'])),
                        holdout_failures=np.array(later)[done].sum(),holdout_runs=5*sum(done),
                        ids=' '.join(str(i) for i,z0 in zip(ids,done) if z0),path=' '.join(str(ids[i]) for i in z['path'])))
    assert len(out)==6*len(budgets)*32*len(methods)
    save(O/'schedules.csv',out)
    data=pd.DataFrame(out)
    s=data.groupby(['project','condition','budget','method'])[['P','B','used','n_exec','confirmed','ontime','holdout_failures','holdout_runs']].mean().reset_index()
    s.to_csv(O/'summary.csv',index=False)
    print(s[s.condition=='linked_prefix'].pivot(index=['project','budget'],columns='method',values='confirmed').round(3).to_string())
    print('runs',len(data))
if __name__=='__main__':run(validate())

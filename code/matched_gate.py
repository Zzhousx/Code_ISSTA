from concurrent.futures import ProcessPoolExecutor,as_completed
from common import *
from cases import amini
O=OUT/'gate'
engine=None
def run(p):
    global engine
    from probe_full_engine import Search,tape
    from probe_small_engine import simulate,A_BUDGET
    out=[]
    if p!='Amini':
        if engine is None:engine=Search()
        with np.load(OLD/'pools'/(p+'.npz')) as z:
            ids,c,F,B=z['item_id'],z['cost'],z['F'],float(z['B_pass'])
        pos=F>750;inter=pos&(F<2500)
    for sd in SEEDS:
        if p=='Amini':
            a=amini(sd,False);ids=a.ids
            pos=np.array([np.mean(y)>.3 for y in a.yy]);inter=pos&np.array([np.mean(y)<1 for y in a.yy])
        else:raw=tape(p,sd,ids,F)
        for b in (A_BUDGET if p=='Amini' else RATIOS):
            for st in ([-1,*range(20,52)] if p=='Amini' else [-1]):
                for m in ['plan95','direct95','defer95','deferPlan95']:
                    if p=='Amini':
                        z=simulate(a,b,m,'orig',.30,.05,'base',tie_stream=st if st>=0 else None)
                        t=z['times'];n=z['n'];used=z['diagnostics']['used'];steps=n.sum()
                    else:n,s,t,_,steps,used,*_=engine.evaluate(p,sd,ids,c,B,raw,b,m)
                    ok=t>0
                    out.append(dict(project=p,seed=sd,budget=b,stream=st,method=m,tp=(ok&pos).sum(),fp=(ok&~pos).sum(),
                         tp_int=(ok&inter).sum(),steps=steps,used=used,distinct=(n>0).sum(),ids=' '.join(map(str,np.array(ids)[ok]))))
    save(O/f'parts/{p}.csv',out)
    return p
def summary():
    import pandas as pd
    x=pd.concat([pd.read_csv(O/f'parts/{p}.csv',dtype={'ids':str},keep_default_na=False) for p in PROJECTS+['Amini']])
    hist=pd.read_csv(ROOT/'runs/probe_runs.csv',dtype={'ids':str},keep_default_na=False).query('method in ["plan95","direct95","defer95"]')
    chk=x.merge(hist,on='project seed budget stream method tp fp tp_int steps ids'.split(),validate='1:1')
    assert len(chk)==len(hist)==7884 and np.allclose(chk.used_x,chk.used_y,rtol=1e-10)
    print('unchanged checks',len(chk),'new',len(x)-len(chk),'fp',x.fp.sum())
    out=[]
    for source,s,unit in [('Python',x[x.project!='Amini'],'project'),('Amini',x[(x.project=='Amini')&(x.stream==-1)],'seed'),('Amini32',x[x.stream>=0],'seed')]:
        for b,g in s.groupby('budget'):
            v=g.groupby([unit,'method']).tp.mean().unstack()
            idx=np.random.default_rng(20261220).integers(len(v),size=(10000,len(v)))
            d=v.deferPlan95-v.defer95;lo,hi=np.quantile(d.values[idx].mean(axis=1),[.025,.975])
            out.append(dict(source=source,budget=b,**v.mean().to_dict(),paired_gain=d.mean(),lo=lo,hi=hi,
                      wins=(d>0).sum(),ties=(d==0).sum(),losses=(d<0).sum()))
    save(O/'summary.csv',out)
    print(pd.DataFrame(out).round(3).to_string(index=False))
if __name__=='__main__':
    if '--audit' not in sys.argv:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(run,p) for p in ['Amini',*PROJECTS]]):print(f.result(),flush=True)
    summary()

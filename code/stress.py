from concurrent.futures import ProcessPoolExecutor,as_completed
from common import *
from probe_full_engine import Search,tape

engine=None
M=BASE+['defer95','defer50','deferMean','planOne']
def study(p):
    global engine
    if engine is None:engine=Search()
    with np.load(OLD/'pools'/(p+'.npz')) as z:
        ids,c,F,B=z['item_id'],z['cost'],z['F'],float(z['B_pass'])
    import pandas as pd
    sub=pd.read_csv(DATA/'items.csv').query('project==@p')
    assert np.array_equal(ids,sub.item.values) and np.array_equal(F,sub.shuffle.values)
    out=[];req=boundary(2500)
    for env,vec,alphas in [('shuffle',F,(0,1,9)),('ordinary',sub.baseline.values,(0,))]:
        pos=vec>750;inter=pos&(vec<2500)
        for sd in SEEDS:
            raw=tape(p,sd,ids,vec)
            for alpha in alphas:
                price=c+alpha*c.mean() if alpha else c
                for b in RATIOS:
                    for m in M:
                        n,s,t,_,steps,used,*_=engine.evaluate(p,sd,ids,price,B,raw,b,m)
                        ok=t>0
                        assert np.array_equal(s>=req[n],ok)
                        assert np.isclose(n@price,used)
                        out.append(dict(project=p,seed=sd,environment=env,alpha=alpha,budget=b,method=m,
                            tp=(pos&ok).sum(),tp_int=(inter&ok).sum(),fp=(ok&~pos).sum(),steps=steps,used=used,
                            ontime=(pos&ok&(t<=B*b)).sum(),B=B*b,ids=' '.join(map(str,ids[ok]))))
    save(OUT/f'prices/parts/{p}.csv',out)
    return p
def summary():
    import pandas as pd
    x=pd.concat([pd.read_csv(OUT/f'prices/parts/{p}.csv',dtype={'ids':str},keep_default_na=False) for p in PROJECTS])
    orig=x.query('environment=="shuffle" and alpha==0')
    chk=pd.read_csv(ROOT/'runs/probe_runs.csv',dtype={'ids':str},keep_default_na=False).query('project!="Amini"')
    keys=['project','seed','budget','method']
    assert len(x)==57600 and len(orig)==len(chk)==14400
    merged=orig.merge(chk,on=keys+['tp','tp_int','fp','steps','ids'],validate='1:1')
    assert len(merged)==len(chk) and np.allclose(merged.used_x,merged.used_y,rtol=1e-10)
    print('original controls reproduced',len(merged),'FP',x.fp.sum())
    out=[]
    agg=x.groupby(['environment','alpha','budget','method','project'])[['tp','tp_int','ontime','fp','steps']].mean().reset_index()
    agg.to_csv(OUT/'prices/projects.csv',index=False)
    for (env,a,b),g in agg.groupby(['environment','alpha','budget']):
        v=g.pivot(index='project',columns='method',values='tp')
        ix=np.random.default_rng(20261220).integers(30,size=(10000,30))
        for q in ['95','50','Mean']:
            d={}
            for method in ['plan','direct','defer']:
                d[method]=v[method+q].mean()
                d[method+'_int']=g[g.method==method+q].tp_int.mean()
            for against in ['direct','defer']:
                delta=(v['plan'+q]-v[against+q]).values
                d['vs_'+against]=delta.mean()
                d[against+'_lo'],d[against+'_hi']=np.quantile(delta[ix].mean(axis=1),[.025,.975])
            out.append(dict(environment=env,alpha=a,budget=b,rate=q,**d))
    save(OUT/'prices/summary.csv',out)
    print(pd.DataFrame(out).query('rate=="95"')[['environment','alpha','budget','plan','direct','defer','vs_defer','defer_lo','defer_hi']].round(3).to_string(index=False))
if __name__=='__main__':
    if '--audit' not in sys.argv:
        with ProcessPoolExecutor(max_workers=3) as pool:
            for f in as_completed([pool.submit(study,p) for p in PROJECTS]):print(f.result(),flush=True)
    summary()

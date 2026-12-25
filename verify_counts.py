"""Recompute headline results, paired intervals and cost decomposition checks from the supplied runs."""
from pathlib import Path
import sys
for key in ['bottleneck','cffi','colorama']:
    try:
        if not getattr(__import__(key),'__file__',None):sys.modules[key]=None
    except ImportError:pass
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
def read(name,runs=False):
    return pd.read_csv(D/('runs' if runs else 'tables')/(name+'.csv'))
def same(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-8)
def main():
    full=pd.concat([read('full_runs',True),read('full_stages',True)],ignore_index=True)
    full['scope']='full';full['mode']='base';full['tau']=.30;full['delta']=.05
    cases=read('cases_runs',True)
    df=pd.concat([full,cases],ignore_index=True)
    df['dataset']=np.where(df.project=='Amini','Amini','CANNIER')
    df['tp_always']=df.tp-df.tp_int
    df['tp_mid']=df.tp_int-df.tp_high
    df['on_time']=df.tp-df.late_tp
    assert len(full)==38880 and len(cases)==39696 and df.fp.eq(0).all()
    assert (df.tp<=df.oracle).all() and (df.oracle<=df.reachable).all()
    keys=['dataset','scope','budget','rule','mode','tau','delta','method']
    assert not df.duplicated(keys+['seed','project']).any()
    cols=['tp','tp_always','tp_int','tp_high','tp_mid','on_time','oracle','reachable','positive','intermittent','high']
    check=df.groupby(keys)[cols].sum().div(12).sort_index()
    exp=read('summary').set_index(keys).sort_index()
    assert check.index.equals(exp.index) and len(exp)==458
    same(check[cols],exp[cols])
    same(check.tp/check.positive,exp.tp_pooled)
    print('All 458 finite-replay summaries agree on counts and denominators.')
    cost=pd.read_csv(D/'time_accounting.csv')
    assert np.allclose(cost.first_s+cost.before_s+cost.after_s,cost.total)
    assert (cost.first_n+cost.before_n+cost.after_n==cost.total_n).all()
    base=df[(df['mode']=='base')&(df.rule=='orig')&(df.scope=='full')]
    joint=cost.merge(base,on=['project','seed','method'],suffixes=('_cost',''))
    joint=joint[((joint.dataset=='CANNIER')&(joint.budget==1))|((joint.dataset=='Amini')&(joint.budget==.10))]
    assert len(joint)==len(cost)==2976
    same(joint.total,joint.used);same(joint.tp_cost,joint.tp);same(joint.total_n,joint.n_exec)
    print('Matched costs and executions for all 2,976 accounting runs.')
    s=read('sensodat_runs',True)
    assert len(s)==810 and s.fp.eq(0).all()
    sdkeys=['kappa','budget','method']
    same(s.groupby(sdkeys).tp.mean().sort_index(),read('sensodat').set_index(sdkeys).sort_index().tp)
    pairs=read('contrasts')
    pairs=pairs[(pairs.scope=='full')&(pairs.rule=='orig')&(pairs['mode']=='base')]
    for r in pairs.itertuples():
        if r.dataset=='SensoDat':z=s[(s.kappa==5)&(s.budget==r.budget)]
        else:z=base[(base.dataset==r.dataset)&(base.budget==r.budget)]
        v=z.groupby([r.unit,'method']).tp.mean().unstack()
        x=(v[r.A]-v[r.B]).round(12).to_numpy()
        assert len(x)==r.units and (x>0).sum()==r.wins and (x<0).sum()==r.losses
        idx=np.random.default_rng(20261220).integers(len(x),size=(10000,len(x)))
        lo,hi=np.quantile(x[idx].mean(1),[.025,.975])
        same([x.mean(),lo,hi],[r.tp_diff,r.tp_lo,r.tp_hi])
    print(len(pairs),'full-pool contrasts verified including paired intervals.')
    for method,expected in [('plan95',11),('direct95',3),('directMean',6)]:
        q=base[(base.project=='Amini')&(base.budget==.1)&(base.method==method)]
        assert q.t3.notna().sum()==expected
        if method!='directMean':assert (q.t3<=q.B).sum()==expected
    overlap=read('discovery_overlap')
    same(overlap.shared_diff+overlap.exclusive_diff,overlap.total_diff)
    cap=read('cap_check')
    assert len(cap)==1440 and (cap.capped!=cap.uncapped).sum()==1
    cap=read('ads_cap_prior')
    assert len(cap)==126 and (cap.capped==cap.uncapped).all()
    for label,n in [('full_parity',9408),('cases_amini_parity',216),('sensodat_parity',450)]:
        r=read(label,True);assert len(r)==n and r.ok.eq(1).all()
    print('Milestones, cap comparisons, historical overlap and count differences verified.')
if __name__=='__main__':main()

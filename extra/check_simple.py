"""Post hoc matched control. All existing cases and budgets. No parameter fitting."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
from common import *
here=OUT/"extra";here.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(here))
from cases import amini
from probe_small_engine import A_BUDGET,rate
from collections import Counter
def control(a,b,stream,progress):
    rng=np.random.default_rng(np.random.SeedSequence((a.seed,1000+stream,2000+A_BUDGET.index(b))))
    B=b*a.unit;K=len(a.ids);x=0.;n=[0]*K;s=[0]*K;c=[0.]*K;live=set(range(K));times={};fb=0
    R=next(t for t in range(1,11) if boundary(10)[t]<=t)
    assert R==9
    while live and x<B:
        clean=[i for i in sorted(live) if n[i]==s[i]]
        if not clean:fb+=1
        def score(i):
            cost=c[i]/n[i] if n[i]>0 else a.means[0]
            if progress and clean:
                return 1/((R-n[i])*cost)
            return rate(n[i],s[i],'95')/cost
        scores={i:score(i) for i in clean or sorted(live)}
        mx=max(scores.values());ties=[i for i,v in scores.items() if v>=mx-1e-12]
        i=ties[0] if len(ties)==1 else ties[rng.integers(len(ties))]
        x+=a.cc[i][n[i]];c[i]+=a.cc[i][n[i]];s[i]+=a.yy[i][n[i]];n[i]+=1
        if s[i]>=boundary(len(a.yy[i]))[n[i]]:
            assert a.yy[i].mean()>.30
            times[a.ids[i]]=x
        if n[i]==len(a.yy[i]) or a.ids[i] in times:live.remove(i)
    return times,fb
rec={(r['setting'],int(r['seed']),float(r['budget']),int(r['stream']),r['method']):r for r in rows(RECORDS/'routes/review_runs.csv')}
out=[];summary=[]
for setting in ['base','first10','collision']:
 for b in A_BUDGET:
    tmp=[]
    for sd in SEEDS:
        a=amini(sd,False,setting);a.unit=amini(sd,False).unit
        for st in range(20,52):
            h=rec[setting,sd,b,st,'clean'];p=rec[setting,sd,b,st,'plan95']
            baseline,_=control(a,b,st,False)
            assert set(baseline)==set(h['ids'].split()) and sum(v<=b*a.unit for v in baseline.values())==int(h['ontime'])
            t,fb=control(a,b,st,True)
            r=dict(setting=setting,budget=b,seed=sd,stream=st,plan=int(p['tp']),NoPass=int(h['tp']),simple=len(t),plan_on=int(p['ontime']),simple_on=sum(v<=b*a.unit for v in t.values()),identical=int(set(t)==set(p['ids'].split())),fb_steps=fb,ids=' '.join(t))
            tmp.append(r);out.append(r)
    x=np.array([[r[k] for k in ['plan','NoPass','simple','plan_on','simple_on','identical','fb_steps']] for r in tmp])
    delta=x[:,0]-x[:,2];avg=delta.reshape(12,32).mean(1)
    ci=np.quantile(avg[np.random.default_rng(20261220).integers(12,size=(10000,12))].mean(1),[.025,.975])
    s=dict(setting=setting,budget=b,plan=x[:,0].mean(),NoPass=x[:,1].mean(),simple=x[:,2].mean(),diff=delta.mean(),lo=ci[0],hi=ci[1],ontime_diff=(x[:,3]-x[:,4]).mean(),wins=(delta>0).sum(),ties=(delta==0).sum(),losses=(delta<0).sum(),same_ids=x[:,5].sum(),fallback_steps=x[:,6].sum())
    print(s);summary.append(s)
save(here/'simple_runs.csv',out);save(here/'simple_summary.csv',summary)

"""Exploratory reviewer check on the frozen Amini pool. No modifications to artifact code.
python -B check_premium.py  
"""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
from common import *
here=OUT/"extra";here.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(here))
from cases import amini,Case
from probe_small_engine import simulate,rate,projection,A_BUDGET
from collections import Counter
def run(a,b,st,ban):
    # Reproduce main planner. The single ablation masks reruns whose current
    # estimated cost exceeds c0 while an untried candidate is available.
    K=len(a.ids);B=a.unit*b;c0,cF,cP=a.means
    cap=math.ceil(B/min(cF,cP))+1
    rng=np.random.default_rng(np.random.SeedSequence((a.seed,1000+st,2000+A_BUDGET.index(b))))
    n=np.zeros(K,int);s=np.zeros(K,int);C=np.full(K,c0)
    fc=np.zeros(K);pc=np.zeros(K);T=0.;hits=set();alive=np.ones(K,bool)
    times=[];path=[];expensive=[];events=[];ids=set()
    costed=np.zeros(K);backup=np.zeros(K)
    def update(i):
        q=rate(int(n[i]),int(s[i]),'95')
        m=projection(int(n[i]),int(s[i]),q,.30,.05,'orig',0)
        costed[i]=1/(m*C[i]) if m<=cap else 0.
        backup[i]=(s[i]+1)/((n[i]+2)*C[i])
    for i in range(K):update(i)
    while T<B and alive.any():
        cold=(n==0)
        pool=alive.copy()
        if ban and cold.any():pool&=C<=c0
        v=np.where(pool,costed,-np.inf)
        if v.max()<=0:v=np.where(pool,backup,-np.inf)
        tie=np.flatnonzero(v>=v.max()-1e-12)
        i=tie[0] if len(tie)==1 else tie[rng.integers(len(tie))]
        if cold.any() and C[i]>c0:
            assert not ban and n[i]>0
            expensive.append(i)
            if i not in ids:
                ids.add(i)
                events.append((a.ids[i],int(n[i]),int(s[i]),C[i]/c0))
        y=a.yy[i][n[i]];c=a.cc[i][n[i]]
        T+=c;n[i]+=1;s[i]+=y;path.append(i)
        if y:fc[i]+=c
        else:pc[i]+=c
        C[i]=(fc[i]+pc[i])/n[i]
        if s[i]>=boundary(len(a.yy[i]))[n[i]]:
            assert a.yy[i].mean()>.3
            hits.add(a.ids[i]);times.append(T);alive[i]=False
        if n[i]==len(a.yy[i]):alive[i]=False
        if alive[i]: update(i)
    if not ban:
        z=simulate(a,b,'plan95','orig',.30,.05,'base',tie_stream=st)
        assert list(z['path'])==path
    return hits,int(sum(t<=B for t in times)),events
def remove(a,rid):
    keep=[i for i,v in enumerate(a.ids) if v!=rid]
    ids,yy,cc=([ls[i] for i in keep] for ls in (a.ids,a.yy,a.cc))
    c=np.concatenate(cc);y=np.concatenate(yy)
    return Case('Amini',a.seed,False,ids,yy,cc,np.array([]),0.,a.unit,(c.mean(),c[y==1].mean(),c[y==0].mean()),[])
frozen={(int(r['seed']),float(r['budget']),int(r['stream']),r['method']):r for r in rows(RECORDS/'routes/review_runs.csv') if r['setting']=='base'}
out=[];ev=[];summary=[]
for setting,budgets in [('all',A_BUDGET),('omit33',[.1]),('first10',[.1]),('collision',[.1])]:
    for b in budgets:
        tmp=[]
        for sd in SEEDS:
            a=amini(sd,False)
            if setting=='omit33':a=remove(a,'RouteScenario_33')
            elif setting in ('first10','collision'):
                z=amini(sd,False,setting);z.unit=a.unit;a=z
            for st in range(20,52):
                hits,o,events=run(a,b,st,False);ban,p,_=run(a,b,st,True)
                comp=simulate(a,b,'defer95','orig',.30,.05,'base',tie_stream=st)
                d={a.ids[i] for i,t in enumerate(comp['times']) if t>0}
                if setting=='all':
                    for m,h in [('plan95',hits),('defer95',d)]:
                        row=frozen[sd,b,st,m]
                        assert set(row['ids'].split())==h and len(h)==int(row['tp'])
                rec=dict(setting=setting,budget=b,seed=sd,stream=st,plan=len(hits),capped=len(ban),defer=len(d),plan_by_B=o,capped_by_B=p,events=len(events),routes=' '.join(sorted(hits)),masked_routes=' '.join(sorted(ban)))
                out.append(rec);tmp.append(rec)
                for rid,n,s,c in events:ev.append(dict(setting=setting,budget=b,seed=sd,stream=st,route=rid,n=n,s=s,ratio=c,ever_confirmed=int(rid in hits)))
        x=np.array([[r[k] for k in ['plan','capped','defer','plan_by_B','capped_by_B','events']] for r in tmp])
        diff=x[:,0]-x[:,1];avg=diff.reshape(12,32).mean(1)
        ci=np.quantile(avg[np.random.default_rng(20261220).integers(12,size=(10000,12))].mean(1),[.025,.975])
        s=dict(setting=setting,budget=b,plan=x[:,0].mean(),masked=x[:,1].mean(),defer=x[:,2].mean(),diff=diff.mean(),lo=ci[0],hi=ci[1],by_B_diff=(x[:,3]-x[:,4]).mean(),wins=(diff>0).sum(),ties=(diff==0).sum(),losses=(diff<0).sum(),affected=(x[:,5]>0).sum())
        print(s);summary.append(s)
save(here/'results.csv',out);save(here/'summary.csv',summary);save(here/'costly_reruns.csv',ev)
print(Counter(e['route'] for e in ev if e['setting']=='all' and e['budget']==.1))

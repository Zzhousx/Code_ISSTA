"""Construct paired queues, full Amini pools, and offline reference data."""
from common import *
from collections import defaultdict
from dataclasses import dataclass

EVENTS=['collisions_layout','collisions_pedestrian','collisions_vehicle','red_light']
@dataclass
class Case:
    project:str
    seed:int
    queue:bool
    ids:list
    yy:list
    cc:list
    cold:np.ndarray
    discovery:float
    unit:float
    means:tuple
    records:list

@lru_cache(None)
def route_data():
    groups=defaultdict(list)
    for r in rows(CLEAN/'data/amini_transfuser_canonical.csv'):
        assert int(r['outcome'])==int(any(float(r[t])>0 for t in EVENTS))
        groups[r['route_id']].append(r)
    assert len(groups)==36 and sum(len(v) for v in groups.values())==500
    assert sum(int(r['outcome']) for g in groups.values() for r in g)==251
    return {k:sorted(groups[k],key=lambda r:int(r['repetition_id'])) for k in sorted(groups,key=lambda i:int(i.split('_')[1]))}

def amini(seed,queue,change='base'):
    ids=[];yy=[];cc=[];cold=[];rec=[];discovery=0.;allc=[];ally=[]
    groups=route_data()
    for (rid,recs),ch in zip(groups.items(),np.random.SeedSequence(seed).spawn(37)):
        if change=='first10':recs=recs[:10]
        events=EVENTS[:-1] if change=='collision' else EVENTS
        y=np.array([int(any(float(r[t])>0 for t in events)) for r in recs],np.int8)
        c=np.array([float(r['duration']) for r in recs]);assert np.all(c>0)
        if not queue:allc.append(c);ally.append(y)
        ix=np.random.default_rng(ch).permutation(len(y))
        if queue:
            discovery+=c[ix[0]]
            if not y[ix[0]]:continue
            cold.append(c[ix[0]])
        ids.append(rid);rec.append([recs[j] for j in ix])
        ix=ix[int(queue):]
        yy.append(y[ix]);cc.append(c[ix])
    if queue:
        unit=sum(cold); means=(np.mean(cold),)*3 if cold else (1.,)*3
    else:
        unit=sum(sum(c) for c in allc)
        c=np.concatenate(allc);y=np.concatenate(ally)
        means=c.mean(),c[y==1].mean(),c[y==0].mean()
    return Case('Amini',seed,queue,ids,yy,cc,np.array(cold),discovery,unit,means,rec)

def queue_cannier(name,seed,pool):
    iid,F,c=pool
    ids=[];yy=[];cc=[];cold=[]
    for i in np.flatnonzero(F):
        y=sequence(name,seed,iid[i],int(F[i]))
        if y[0]:
            ids.append(str(iid[i]));yy.append(y[1:]);cold.append(c[i])
            cc.append(np.broadcast_to(c[i],(2499,)))
    means=(np.mean(cold),)*3 if cold else (1.,)*3
    return Case(name,seed,True,ids,yy,cc,np.array(cold),float(sum(c)),sum(cold),means,[])

def reference(a,rule='orig',tau=.3,delta=.05):
    # Only grading receives the entire outcome vectors. Keep prevalence strata
    # fixed by full-pool frequency; the reference label uses remaining records.
    M=np.array([len(y) for y in a.yy],int);F=np.array([y.sum() for y in a.yy],int)
    orig=(F+int(a.queue))/(M+int(a.queue))
    pos=F/M>tau
    if tau==.30:assert np.all(pos==(orig>tau))
    inter=pos&(F<M);high=inter&(orig>=.8)
    req=[boundary(m,rule,tau,delta) for m in M]
    ci=np.array([first(y,r) for y,r in zip(a.yy,req)],int)
    reach=pos&(ci>0);plans=[]
    for i in np.flatnonzero(reach):
        costs=a.cc[i][:ci[i]]
        plans.append((math.fsum(costs),float(costs[-1])))
    best=np.array([np.any(r[1:f+1]<=np.arange(1,f+1)) for r,f in zip(req,F)],bool)
    assert np.all(~reach|best)
    counts=dict(K=len(M),positive=pos.sum(),intermittent=inter.sum(),high=high.sum(),
        possible=(best&pos).sum(),reachable=reach.sum(),reachable_int=(reach&inter).sum(),reachable_high=(reach&high).sum(),
        fixed_mid=((orig>.3)&(orig<.8)).sum(),fixed_high=((orig>=.8)&(orig<1)).sum())
    return dict(M=M,F=F,orig=orig,pos=pos,inter=inter,high=high,ci=ci,plans=plans,counts=counts)

def check_case(a,ref,entry):
    v=ref['counts']
    checks=dict(queue_size=v['K'],positive=v['positive'],always=v['positive']-v['intermittent'],
        intermittent=v['intermittent'],below_or_equal_tau=v['K']-v['positive'],reachable_positive=v['reachable'],
        reachable_intermittent=v['reachable_int'],moderate=v['intermittent']-v['high'],
        reachable_moderate=v['reachable_int']-v['reachable_high'],discovery_s=a.discovery,one_queue_pass_s=a.unit)
    for k,x in checks.items():
        assert math.isclose(float(entry[k]),x,abs_tol=1.e-6,rel_tol=1.e-10),(a.project,a.seed,k,entry[k],x)

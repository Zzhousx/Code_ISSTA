"""Scheduler for Amini and for post-discovery queues. No evaluation labels."""
from common import *
from stages import stages
from time import perf_counter_ns

Q_METHODS=BASE+['fixed10','cheap10','APGAI','SH']
A_METHODS=BASE+['RerunK-10','APGAI','SH']
A_BUDGET=(.05,.10,.20)
Q_BUDGET=(1,3,6,9)
A_IDX={'APGAI':2,'directMean':3,'planMean':4,'plan95':6,'direct95':7,'RerunK-10':8,
       'plan50':10,'direct50':10,'SH':11}

@lru_cache(None)
def rate(n,s,key):
    return (s+1.)/(n+2.) if key=='Mean' else float(betaincinv(s+1,n-s+1,int(key)/100.))

@lru_cache(None)
def projection(n,s,q,tau,delta,rule,M):
    if rule!='orig':
        req=boundary(M,rule,tau,delta)
        m=np.arange(1,M-n+1)
        ix=np.flatnonzero(s+m*q>=req[n+1:])
        return int(ix[0]+1) if len(ix) else math.inf
    if q<=tau:return math.inf
    def crosses(m):
        t=n+m
        return (s+m*q)/t-math.sqrt(math.log(2*t*(t+1)/delta)/(2*t))>tau
    lo=0;hi=1
    while not crosses(hi):
        lo,hi=hi,hi*2
        if hi>2**48:return math.inf
    while hi-lo>1:
        m=(lo+hi)//2
        if crosses(m):hi=m
        else:lo=m
    return hi

def simulate(a,b,method,rule,tau,delta,mode,writer=None,run_id=None,tie_stream=None):
    # The environment returns only the next requested draw, its cost and
    # exhaustion. Physical lengths enter priorities only in finite-pool modes.
    defer=method.startswith('defer')
    minimum=method=='planOne'
    if defer:method='plan95' if method=='deferPlan95' else method.replace('defer','direct')
    if minimum:method='plan95'
    K=len(a.ids);B=float(a.unit*b);c0,cF,cP=a.means
    prior=int(a.queue);lengths=[len(v) for v in a.yy]
    req=[boundary(M,rule,tau,delta) for M in lengths]
    if a.queue:
        rng=rng_for(a.project,a.seed,101+Q_BUDGET.index(b))
        cap=b*K+1
    else:
        mi=16 if mode=='shared_rng' else A_IDX[method]
        if tie_stream is not None:mi=tie_stream
        rng=np.random.default_rng(np.random.SeedSequence((a.seed,1000+mi,2000+A_BUDGET.index(b))))
        cap=math.ceil(B/min(cF,cP))+1
    if mode=='uncapped' or rule!='orig':cap=math.inf
    planning=method.startswith('plan')
    direct=method.startswith('direct')
    key=method.replace('plan','').replace('direct','') if planning or direct else 'Mean'
    n=[0]*K;s=[0]*K;fc=a.cold.tolist() if prior else [0.]*K;pc=[0.]*K
    alive=np.ones(K,bool);score=np.zeros(K);backup=np.zeros(K);times=np.zeros(K)
    seen=set();focus=-1;left=0;stats=[0];path=[];used=0.;fb=0;tfb=0.;cfb=0;first_fb=0
    pruned=0;ties=0;pass_sum=0.;pass_count=0
    def refresh(i):
        nonlocal pruned
        t=n[i];f=s[i];den=t+prior
        cost=(fc[i]+pc[i])/den if den else c0
        # Optional upper bound from physical length only, never from hindsight costs.
        if mode=='feasible' and f+lengths[i]-t<req[i][-1]:
            pruned+=1;alive[i]=False;score[i]=backup[i]=-np.inf;return
        backup[i]=((f+1.)/(t+2.))/cost
        if planning or direct:
            u=int(mode=='warm' and prior)
            q=1. if minimum else rate(t+u,f+u,key)
            if planning:
                m=projection(t,f,q,tau,delta,rule,lengths[i] if rule!='orig' else 0)
                score[i]=1./(m*cost) if m<=cap and math.isfinite(m) else 0.
            else:score[i]=q/cost
        else:score[i]=backup[i]
    def pick(v):
        nonlocal ties
        z=np.flatnonzero(v>=v.max()-1e-12)
        if len(z)>1:ties+=1;return int(z[rng.integers(len(z))])
        return int(z[0])
    def choose_apgai():
        nonlocal ties
        cold=[j for j in range(K) if alive[j] and n[j]==0]
        if cold:
            # All new candidates need a fresh confirmation observation.
            # Queue discovery costs are known at initialization.
            if prior:
                low=min(fc[j] for j in cold)
                cold=[j for j in cold if fc[j]<=low+1e-9]
            if len(cold)>1:ties+=1
            return cold[rng.integers(len(cold))]
        p0=pass_sum/pass_count if prior and pass_count else cP
        for j in range(K):
            if not alive[j]:continue
            t=n[j];f=s[j];u=(1.+f)/(t+2.)
            cm=u*(fc[j]/(f+prior) if f+prior else cF)+(1-u)*(pc[j]/(t-f) if t>f else p0)
            score[j]=math.sqrt(t)*(f/t-tau)/cm
        return pick(score)
    start=perf_counter_ns()
    for i in range(K):refresh(i)
    if method=='SH':gen=stages(alive,backup,rng,stats)
    if method in ('fixed10','cheap10'):
        order=rng.permutation(K)
        if method=='cheap10':order=order[np.argsort(a.cold[order],kind='stable')]
        head=0
    ticks=perf_counter_ns()-start
    tol=max(1.e-10,1.e-12*B) if prior else 0.
    while B-used>tol and alive.any():
        tic=perf_counter_ns();fallback=False
        if method=='SH':
            i=next(gen)
        elif method=='APGAI':i=choose_apgai()
        elif method in ('fixed10','cheap10'):
            while head<K and (not alive[order[head]] or n[order[head]]>=10):head+=1
            i=int(order[head]) if head<K else pick(backup)
        elif method=='RerunK-10' and focus>=0 and alive[focus] and left>0:i=focus
        else:
            focus=-1
            fallback=planning and score.max()<=0.
            if fallback and mode=='stop':break
            if defer and 0 in n:
                masked=score.copy()
                for j in range(K):
                    if n[j]>0 and s[j]==0:masked[j]=-np.inf
                i=pick(masked)
                assert n[i]==0 or s[i]>0
            else:i=pick(backup if fallback else score)
        assert alive[i]
        ticks+=perf_counter_ns()-tic
        t=n[i];y=int(a.yy[i][t]);cost=float(a.cc[i][t]);used+=cost
        path.append(i)
        if fallback:
            if fb==0:first_fb=len(path)
            fb+=1;tfb+=cost
        tic=perf_counter_ns()
        n[i]+=1;s[i]+=y
        if y:fc[i]+=cost
        else:pc[i]+=cost;pass_sum+=cost;pass_count+=1
        if method=='RerunK-10':
            if focus==i:left-=1
            elif s[i] and i not in seen:focus=i;left=10;seen.add(i)
        confirmed=s[i]>=req[i][n[i]];exhausted=n[i]==lengths[i]
        if confirmed:
            times[i]=used
            if fallback:cfb+=1
        if confirmed or exhausted:
            alive[i]=False;score[i]=backup[i]=-np.inf
        else:refresh(i)
        ticks+=perf_counter_ns()-tic
        if writer is not None:
            writer.writerow((run_id,len(path),a.ids[i],n[i],y,cost,used,int(fallback),int(confirmed),int(exhausted)))
    return dict(n=np.array(n,int),s=np.array(s,int),times=times,path=path,
        diagnostics=dict(n_exec=len(path),B=B,used=used,overtime=max(0.,used-B),fallback_steps=fb,fallback_s=tfb,
        fallback_confirm=cfb,first_fallback=first_fb,near_ties=ties,restores=stats[0],pruned=pruned,
        exhausted=sum(v==m for v,m in zip(n,lengths)),cap=cap if math.isfinite(cap) else '',scheduler_ms=ticks/1e6))

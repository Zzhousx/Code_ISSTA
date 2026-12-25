"""Prospective single-worker benchmark. Run with Python 3.12 and the worker from ../fresh."""
from pathlib import Path
import sys,os,random,time,json
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'code'),str(base/'fresh')]
from common import *
from probe_small_engine import rate,projection
B=20.
methods=['direct','progress','plan']
blocks=range(1,9)
dest=OUT/'online'
c0=np.mean([float(r['wall_s']) for r in rows(RECORDS/'live/runs.csv') if r['project']=='loguru' and r['condition']=='linked_prefix' and r['block']=='1'])
ids=sorted(int(r['target']) for r in rows(DATA/'actions.csv') if r['project']=='loguru' and r['condition']=='linked_prefix')
assert len(ids)==12 and math.ceil(B/c0)>=10
def order(k):
    if k>4:return order(k-4)[::-1]
    a=methods.copy();random.Random(8100+k).shuffle(a);return a
def choose(active,rng,m,n,s,t):
    def priority(i):
        a,b=n[i],s[i]; c=t[i]/a if a else c0
        q=rate(a,b,'95')
        if m=='direct':return q/c
        if m=='progress':return 1/((9-a)*c) if a==b else -c/q
        h=projection(a,b,q,.3,.05,'orig',0)
        return 1/(h*c) if h<=math.ceil(B/c0)+1 else -c/((b+1)/(a+2))
    v={i:priority(i) for i in sorted(active)}
    if max(v.values())<0:v={i:-1/z for i,z in v.items()}
    z=[i for i in v if v[i]>=max(v.values())-1e-12]
    return z[0] if len(z)==1 else z[rng.integers(len(z))]
def session(k,m,call):
    rng=np.random.default_rng(8200+k)
    active=set(ids);n=dict.fromkeys(ids,0);s=n.copy();t=dict.fromkeys(ids,0.)
    req=boundary(1000);start=time.perf_counter();elapsed=0.;out=[]
    while active and elapsed<B:
        i=choose(active,rng,m,n,s,t)
        dispatch=time.perf_counter()-start
        if dispatch>=B:break
        r=call(i)
        elapsed=time.perf_counter()-start
        n[i]+=1;s[i]+=r['y'];t[i]+=r['wall_s']
        hit=int(s[i]>=req[n[i]])
        if hit:active.remove(i)
        out.append(dict(block=k,method=m,seq=len(out)+1,target=i,start=dispatch,end=elapsed,n=n[i],s=s[i],hit=hit,**r))
    return out
def run():
    import run_live
    jobs={j['target']:j for j in run_live.tasks() if j['condition']=='linked_prefix' and j['project']=='loguru'}
    assert sorted(jobs)==ids
    assert all({x:str(v) for x,v in j.items()} in rows(DATA/'actions.csv') for j in jobs.values())
    def call(i):return run_live.execute(jobs[i])
    for k in blocks:
        pending=set()
        for m in order(k):
            f=dest/f'{k}_{m}.csv'
            if not f.exists():save(f,session(k,m,call))
            x=rows(f);hit=[int(r['target']) for r in x if int(r['hit']) and float(r['end'])<=B]
            pending.update(hit);print(k,m,len(x),hit,flush=True)
        f=dest/f'{k}_check.csv'
        if pending and not f.exists():
            l=sorted(pending)*5;random.Random(8300+k).shuffle(l)
            save(f,[dict(block=k,target=i,**call(i)) for i in l])
if __name__=='__main__':run()

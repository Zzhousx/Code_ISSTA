"""Diagnostic on Amini. Costs normalized by pooled mean. The offline pairs are NOT a scheduling trial."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
from common import *
here=OUT/"extra";here.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(here))
from cases import amini,route_data
from probe_small_engine import simulate,rate,projection
from collections import Counter
def prefix_pairs(a,seed):
    v=[]
    for rid,y,c in zip(a.ids,a.yy,a.cc):
        c=c/a.means[0]
        end=np.flatnonzero(y.cumsum()>=boundary(len(y))[1:])
        t=end[0]+1 if len(end) else None
        for n in range(1,9):
            s=int(y[:n].sum());m=projection(n,s,rate(n,s,'95'),.3,.05,'orig',0)
            v.append((rid,n,s,c[:n].mean(),m,float(c[n:t].sum()) if t else None))
    for i,n,s,u,m,x in v:
        for j,k,r,w,l,z in v:
            if i==j or s*k!=r*n or not (u>w and m*u<l*w and math.isfinite(l)):continue
            label=('both' if x!=None and z!=None else 'only_slow' if x!=None else 'only_fast' if z!=None else 'neither')
            yield dict(order=seed,slower=i,cheaper=j,n=n,s=s,k=k,r=r,slow_per=u,fast_per=w,slow_plan=u*m,fast_plan=w*l,status=label,slow_actual=x,fast_actual=z,slow_wins=int(label=='both' and x<z))
a=amini(2000,False)
for i,rid in enumerate(a.ids):
    y=route_data()[rid]
    a.yy[i]=np.array([int(r['outcome']) for r in y]);a.cc[i]=np.array([float(r['duration']) for r in y])
P=list(prefix_pairs(a,'listed'));Q=[]
for seed in SEEDS:
    a=amini(seed,False)
    Q.extend(prefix_pairs(a,seed))
for rows1 in [P,Q]:
    print(len(rows1),Counter(r['status'] for r in rows1),sum(r['slow_wins'] for r in rows1),Counter((r['n']==r['s']) for r in rows1))
    both=[r for r in rows1 if r['status']=='both']
    print('distinct ordered route pairs',len(set((r['slower'],r['cheaper']) for r in both)))
    print(next((r for r in both if r['slow_wins']==1),None))
save(here/'pairs.csv',P+Q)
# Look for the specific equal-rate, already-tried comparison on actual planner paths.
out=[]
for seed in SEEDS:
    a=amini(seed,False)
    for b in (.05,.1,.2):
        for st in range(20,52):
            z=simulate(a,b,'plan95','orig',.30,.05,'base',tie_stream=st)
            n=np.zeros(36,int);s=n.copy();tot=np.zeros(36)
            equal=slow=any2=0
            for i in z['path']:
                if n[i]:
                    J=[j for j in np.flatnonzero(n) if j!=i and n[j]<len(a.yy[j]) and s[j]<boundary(len(a.yy[j]))[n[j]]]
                    any2+=int(bool(J))
                    E=[j for j in J if s[i]*n[j]==n[i]*s[j] and s[j]>0]
                    equal+=int(bool(E))
                    slow+=int(any(tot[i]/n[i]>tot[j]/n[j] for j in E))
                s[i]+=a.yy[i][n[i]];tot[i]+=a.cc[i][n[i]];n[i]+=1
            out.append(dict(seed=seed,budget=b,stream=st,steps=sum(n),reruns=sum(n)-sum(n>0),two_seen=any2,equal_positive_rate=equal,slower_chosen=slow))
save(here/'on_policy.csv',out)
for b in (.05,.1,.2):
    print(b,[(k,sum(r[k] for r in out if r['budget']==b),sum(r[k]>0 for r in out if r['budget']==b)) for k in list(out[0])[3:]])


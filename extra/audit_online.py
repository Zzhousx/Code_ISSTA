"""Validate observed traces against the policy without launching any test processes."""
from online import *
from collections import Counter
source=RECORDS/'online'
jobs={int(r['target']):r for r in rows(DATA/'actions.csv') if r['project']=='loguru' and r['condition']=='linked_prefix'}
def trace(r):
    i=int(r['target']);j=jobs[i];p=json.loads(r['trace'])
    assert [(a[0],a[1]) for a in p]==[(node,part) for node in [j['prefix'],j['nodeid']] for part in ('setup','call','teardown')]
    assert all(a[2]=='passed' for a in p[:-2]+p[-1:]) and p[-2][2]==('passed','failed')[int(r['y'])]
    assert float(r['wall_s'])>=float(r['pytest_s']) and np.isclose(sum(a[3] for a in p),float(r['pytest_s']))
    return i
report=[];checks=[];seen=set()
for k in blocks:
    candidates=set()
    for pos,m in enumerate(order(k)):
        log=rows(source/f'{k}_{m}.csv')
        rng=np.random.default_rng(8200+k)
        active=set(ids);n=dict.fromkeys(ids,0);s=n.copy();t=dict.fromkeys(ids,0.)
        req=boundary(1000);finish=0;on=[]
        for seq,r in enumerate(log,1):
            i=trace(r);assert int(r['seq'])==seq and int(r['block'])==k and r['method']==m
            assert finish<=float(r['start'])<B and i==choose(active,rng,m,n,s,t)
            finish=float(r['end'])
            assert float(r['wall_s'])<=finish-float(r['start'])+1e-5
            n[i]+=1;s[i]+=int(r['y']);t[i]+=float(r['wall_s'])
            hit=int(s[i]>=req[n[i]])
            assert (n[i],s[i],hit)==tuple(int(r[z]) for z in ('n','s','hit'))
            if hit:
                active.remove(i)
                if finish<=B:on.append((i,finish));candidates.add(i)
        assert finish>=B or B-finish<.01 or not active
        report.append(dict(block=k,position=pos+1,method=m,actions=len(log),end=finish,confirmed=len(ids)-len(active),ontime=len(on),first=on[0][1] if on else '',targets=' '.join(str(i) for i,_ in on)))
    if candidates:
        log=rows(source/f'{k}_check.csv')
        a=sorted(candidates)*5;random.Random(8300+k).shuffle(a)
        assert a==[trace(r) for r in log] and all(int(r['block'])==k for r in log)
        for i in candidates:
            h=[r for r in log if int(r['target'])==i]
            checks.append(dict(block=k,target=i,failures=sum(int(r['y']) for r in h),wall=sum(float(r['wall_s']) for r in h)))
            seen.add(i)
        for r in report[-3:]:
            r['verified']=sum(h['failures']==5 and str(h['target']) in r['targets'].split() for h in checks if h['block']==k)
    else:
        for r in report[-3:]:r['verified']=0
print('scheduled actions',sum(r['actions'] for r in report),'checks',5*len(checks),'distinct',len(seen),'failures',sum(h['failures'] for h in checks),'check seconds',sum(h['wall'] for h in checks))
for m in methods:
    h=[r for r in report if r['method']==m]
    print(m,'on time',[x['ontime'] for x in h], 'totals', [sum(x[z] for x in h) for z in ['actions','confirmed','ontime','verified']], 'first',np.median([x['first'] for x in h if x['first']!='']))
save(OUT/'extra/online.csv',report);save(OUT/'extra/rechecks.csv',checks)

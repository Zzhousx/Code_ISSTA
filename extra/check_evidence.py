"""Idealized power and descriptive cross-batch check. These are not fresh executions."""
import csv, math, collections
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"generated/extra";D.mkdir(exist_ok=True,parents=True)
def save(file,x):
    with (D/file).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def threshold(n):
    return math.floor(.3*n+math.sqrt(n*math.log(2*n*(n+1)/.05)/2))+1
assert threshold(9)==9 and threshold(10)==10
out=[]
for p in [.30,.4,.5,.6,.8,.9,1.]:
    d={0:1.}
    for t in range(1,501):
        d={s:d.get(s-1,0)*p+d.get(s,0)*(1-p) for s in range(min(threshold(t),t+1))}
        if t in (10,20,50,100,250,500):
            out.append(dict(p=p,steps=t,probability=1-sum(d.values())))
        if t==10:assert abs(1-sum(d.values())-p**9)<1e-12
save('iid_power.csv',out)
r=collections.defaultdict(list)
with (D.parents[1]/'data/amini_transfuser_canonical.csv').open(encoding='utf-8-sig') as f:
    for t in csv.DictReader(f):r[t['route_id']].append((int(t['raw_index']),int(t['outcome'])))
out=[]
for k,v in r.items():
    if len(v)==20:
        a=[y for _,y in sorted(v)]
        out.append(dict(route=k,first10=sum(a[:10]),second10=sum(a[10:]),cross_first10=int(any(sum(a[:t])>=threshold(t) for t in range(1,11))),second_above_point3=int(sum(a[10:])>3)))
assert len(out)==14
save('two_batches.csv',out)
print(collections.Counter((r['cross_first10'],r['second_above_point3']) for r in out))

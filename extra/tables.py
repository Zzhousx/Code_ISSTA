"""Reaggregate component and downstream results by project before computing paired intervals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from common import *
D=ROOT/'extra';o=OUT/'extra'
o.mkdir(parents=True,exist_ok=True)
metrics={}
intervals=[]
for name,fields in [('component',['tp','inter','postpass']),('panel',['five','ontime','cost5'])]:
    rr=rows(D/(name+'.csv'))
    assert len(rr)==14400
    assert max(int(r['max_n']) for r in rr)<=(2000 if name=='panel' else 2500)
    idx={(r['project'],int(r['seed']),float(r['budget']),r['method']):r for r in rr}
    assert len(idx)==len(rr)
    for b in RATIOS:
        for field in fields:
            v={m:np.array([[float(idx[p,sd,b,m][field]) for sd in SEEDS] for p in PROJECTS]).mean(1) for m in sorted(set(r['method'] for r in rr))}
            metrics[field,b]={m:z.mean() for m,z in v.items()}
            for left,right in [('late','clean95'),('plan95','late'),('clean95','progress'),('plan95','progress'),('plan95','defer95'),('planMean','progress'),('plan50','progress')]:
                d=v[left]-v[right]
                lo,hi=np.quantile(d[np.random.default_rng(20261220).integers(30,size=(10000,30))].mean(1),[.025,.975])
                intervals.append(dict(budget=b,metric=field,left=left,right=right,delta=d.mean(),lo=lo,hi=hi,win=sum(d>0),equal=sum(d==0),loss=sum(d<0)))
                if (left=='late' and field in ('tp','inter','five')) or (b==4 and field=='five' and left=='plan95'):print(b,field,left,right,d.mean(),lo,hi)
save(o/'paired.csv',intervals)
x=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}',r'\toprule',r'&\multicolumn{4}{c}{Confirmed positives} &\multicolumn{4}{c}{On time and failing on five of five}\\',r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',r'Policy / passes & 0.5 & 1 & 2 & 4 & 0.5 & 1 & 2 & 4\\',r'\midrule']
for k,label in [('direct95','Direct 0.95'),('defer95','Defer 0.95'),('RerunK-10','RerunK-10'),('progress','Progress'),('clean95','Countdown 0.95'),('late','Delayed plan'),('plan95',r'\cplan (0.95)'),('plan50','Plan 0.50'),('planMean','Mean plan')]:
    if k in ('progress','plan50'):x.append(r'\midrule')
    x.append(label+''.join(' & %.2f'%metrics[field,b][k] for field in ['tp','five'] for b in RATIOS)+r'\\')
x.extend([r'\bottomrule',r'\end{tabular*}'])
t='\n'.join(x)+'\n'
(o/'component.tex').write_text(t,encoding='utf8',newline='\n')
if (ROOT/'paper/component.tex').exists():assert (ROOT/'paper/component.tex').read_text(encoding='utf8')==t
z=[r for r in rows(D/'simple_runs.csv') if r['setting']=='base' and float(r['budget'])==.1]
print('Three on time',*[sum(int(r[k])>=3 for r in z) for k in ('plan_on','simple_on')])


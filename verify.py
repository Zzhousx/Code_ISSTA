"""Offline audit of the eighth manuscript. Python standard library only. Run without -O."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,median
import csv,hashlib,json,math,sys,re,random

D=Path(__file__).resolve().parent
OUT=D/'generated'
if not __debug__:raise SystemExit("Please use Python without -O to enable the checks.")
def read(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(x,y,tol=1e-7):assert abs(x-y)<=tol,(x,y)
def raw():
    a=list(read('data/ds_transfuser.csv'));v=list(read('data/amini_transfuser_canonical.csv'))
    assert len(a)==len(v)==500
    assert digest(D/'data/ds_transfuser.csv')=='acd5d1adce98489e272d74a358c1ec31fe911f5e034443a394d55be238a0b98d'
    v.sort(key=lambda t:int(t['raw_index']))
    k=Counter();fail=Counter();fields='collisions_layout collisions_pedestrian collisions_vehicle red_light'.split()
    for i,(x,y) in enumerate(zip(a,v)):
        assert i==int(x[''])==int(y['raw_index'])
        assert all(y[f]==s for f,s in x.items() if f)
        rid=x['route_id'];k[rid]+=1
        assert int(y['repetition_id'])==k[rid]
        assert int(y['outcome'])==int(any(float(x[j])>0 for j in fields))
        fail[rid]+=int(y['outcome'])
    assert Counter(k.values())=={10:22,20:14}
    assert sum(fail.values())==251 and sum(fail[r]/n>.3 for r,n in k.items())==23
    assert sum(fail[r]==n for r,n in k.items())==6
    for part,num in [(a[:360],36),(a[360:],14)]:
        assert Counter(Counter(r['route_id'] for r in part).values())=={10:num}
    c0=mean(float(x['duration']) for x in a)
    d=[float(x['duration'])/c0 for x in a if x['route_id']=='RouteScenario_33']
    def work(n,s,q):
        for m in range(1,200):
            t=n+m
            if (s+m*q)/t-math.sqrt(math.log(2*t*(t+1)/.05)/(2*t))>.3:return m
    m0,mf,mp=work(0,0,.95),work(1,1,math.sqrt(.95)),work(1,0,1-math.sqrt(.05))
    assert (m0,mf,mp)==(10,8,25)
    def required(t):
        return math.floor(.30*t+math.sqrt(t*math.log(2*t*(t+1)/.05)/2))+1
    assert [required(t) for t in range(9,13)]==[9,10,11,11]
    assert next(t for t in range(1,21) if t*.95>=required(t))==12
    assert sum(fail[r]==n==10 for r,n in k.items())==5
    print('RQ4: first fractional/integer plans 10/12. Five of 22 ten-run routes failed on every run.')
    assert len(d)==20 and sum(x<m0/mf for x in d)==17 and sum(x<math.sqrt(.95)/.95 for x in d)==0
    assert fail['RouteScenario_33']==20
    f=list(read('records/routes/first33.csv'))
    assert len(f)==21
    for r in f:
        path=r['path'].split()
        assert path[0]=='33' and (path[1]=='33')==(r['method']=='plan95')
        if int(r['seed'])==2001 and int(r['stream'])==26:
            close(float(r['cost33']),1.057,.0005)
            assert path[:9]==['33']*9 if r['method']=='plan95' else path[1]=='4'
    z=list(read('records/routes/cost_invariance.csv'))
    assert len(z)==3456 and all(r['matched']=='1' for r in z)
    assert sum(int(r['draws']) for r in z)==251255
    z=[r for r in z if float(r['budget'])==.10]
    close(mean(float(r['full_pass_fraction']) for r in z),.686,.0005)
    print('Source: 500 pairs, 36 routes, 251 failures. Planning lengths new/fail/pass = 10/8/25.')
    print('Route 33: 17/20 versus 0/20. Normalization checks: 3,456 runs, 251,255 decisions.')
def routes():
    x=list(read('records/routes/review_runs.csv'));assert len(x)==24192
    assert not any(int(r['fp']) for r in x)
    groups=defaultdict(list)
    for r in x:groups[r['setting'],float(r['budget']),r['method']].append(r)
    assert len(groups)==63
    results=[]
    for key,q in groups.items():
        assert len(q)==384 and len(set((i['seed'],i['stream']) for i in q))==384
        vals={k:mean(float(i[k]) for i in q) for k in ('tp','always','inter','ontime','third','nine','overrun_fraction')}
        results.append(dict(setting=key[0],budget=key[1],method=key[2],**vals))
    save('matched_routes.csv',results)
    by={(r['setting'],r['budget'],r['method']):r for r in results}
    for s,exp in [('base',.4557291666666667),('first10',.60677083333),('collision',.21875)]:
        p,g=[by[s,.10,k] for k in ('plan95','defer95')]
        close(p['tp']-g['tp'],exp)
        if s=='base':
            close(p['ontime']-g['ontime'],.4088541666666667)
            close(p['third'],.71875);close(g['third'],.49739583333)
            assert round(p['nine']*384)==1074 and round(p['tp']*384)==1146
            assert [sum('RouteScenario_33' in r['ids'].split() for r in groups['base',.1,m]) for m in ('plan95','defer95')]==[169,0]
    dr=list(read('records/driving/runs.csv'))
    for m,ref in [('plan95',11),('defer95',5),('direct95',3)]:
        d=[r for r in dr if r['method']==m and int(r['reserved'])==0 and float(r['budget'])==.1]
        assert sum(int(r['third_by_deadline']) for r in d if r['stream']=='-1')==ref
        close(mean(int(r['tp']) for r in d if r['stream']!='-1'),by['base',.1,m]['tp'])
    loo=defaultdict(list)
    for r in read('records/routes/loo_runs.csv'):loo[r['removed']].append(int(r['plan95'])-int(r['defer95']))
    assert len(loo)==36 and all(len(a)==384 for a in loo.values())
    ds={k:mean(a) for k,a in loo.items()}
    close(min(ds.values()),.252604166667);close(max(ds.values()),.5104166666667);close(ds['RouteScenario_33'],.294270833333)
    print('Matched Amini at 10%%: %.3f plan, %.3f direct, %.3f defer.'%tuple(by['base',.1,m]['tp'] for m in ('plan95','direct95','defer95')))
    print('Leave-one-route-out: 36/36 positive, range %.3f to %.3f.'%(min(ds.values()),max(ds.values())))
    return by
def suites():
    items={(r['project'],int(r['item'])):(int(r['shuffle']),int(r['baseline']),int(r['scans'])) for r in read('data/items.csv')}
    assert len(items)==89668 and sum(y[0]>750 for y in items.values())==775
    flagged={k for k,v in items.items() if 750<v[0]<2500 and v[1]==0}
    assert len(flagged)==414
    links=set();n=0
    for r in read('data/links.csv'):
        n+=1
        if r['predecessor']!=r['victim']:links.add((r['project'],int(r['victim'])))
    assert n==194457 and len(flagged&links)==350 and sum(items[i][2]==0 for i in flagged)==14
    gains=Counter();pr=Counter();proj=sorted({p for p,i in items})
    assert len(proj)==30
    for r in read('runs/probe_runs.csv'):
        p=r['project'];sign={'plan95':1,'defer95':-1}.get(r['method'],0)
        if not sign or p=='Amini':continue
        b=float(r['budget']);k=r['ids'].split()
        assert len(k)==len(set(k))==int(r['tp'])
        pr[b,p]+=len(k)*sign
        for idx in k:
            f,base,_=items[p,int(idx)]
            assert f>750
            gains[b,'total']+=sign
            gains[b,'always' if f==2500 else 'inter']+=sign
            if f<2500 and base==0:gains[b,'zero']+=sign
    out=[]
    for b in (.5,1,2,4):
        z=[(gains[b,'total']-pr[b,p])/12/29 for p in proj]
        out.append(dict(budget=b,**{f:gains[b,f]/12 for f in ['total','always','inter','zero']},loo_min=min(z),loo_max=max(z)))
    save('suite_attribution.csv',out)
    assert [gains[2,f] for f in ('total','always','inter','zero')]==[2625,1538,1087,998]
    close(out[2]['loo_min'],6.02,.005);close(out[2]['loo_max'],7.55,.005)
    print('Two passes: +%.2f per project, +%.2f total, split %.2f always / %.2f intermittent.'%(gains[2,'total']/360,gains[2,'total']/12,gains[2,'always']/12,gains[2,'inter']/12))

def live():
    v=list(read('records/live/runs.csv'));assert len(v)==840
    jobs=list(read('data/actions.csv'));assert len(jobs)==42
    for b in range(1,21):
        order=jobs.copy();random.Random(61000+b).shuffle(order)
        for i,j in enumerate(order):
            r=v[42*(b-1)+i];assert int(r['block'])==b and all(r[k]==val for k,val in j.items())
            trace=json.loads(r['trace'])
            assert [a[:2] for a in trace]==[[n,t] for n in (r['prefix'],r['nodeid']) if n for t in ('setup','call','teardown')]
            assert all(a[2]=='passed' for a in trace[:-2]+trace[-1:])
            assert trace[-2][2]==('failed' if int(r['y']) else 'passed')
            assert int(r['y'])==int(r['group']=='linked' and r['condition']=='linked_prefix')
    for p,wall in [('loguru',.79),('graphene',1.40)]:
        q=[r for r in v if r['project']==p and r['condition']=='linked_prefix']
        close(median(float(r['wall_s']) for r in q),wall,.005)
    s=list(read('records/live/schedules.csv'));assert len(s)==14976
    assert all(int(r['holdout_failures'])==int(r['holdout_runs'])==5*int(r['confirmed']) for r in s)
    print('Process experiment: 840 actions, 140/140 linked-target failures with the designated prefix. All holdouts checked.')
def tables(by):
    methods='plan95 direct95 defer95 plan50 direct50 defer50 planMean directMean deferMean APGAI RerunK-10 SH FailRerun BayesUCB-Cost Uniform Oracle'.split()
    pool=defaultdict(list)
    for name in ('full_runs','full_stages','cases_runs'):
        for r in read('runs/'+name+'.csv'):
            if r['rule']!='orig' or r.get('scope','full')!='full' or r.get('mode','base')!='base':continue
            a='Amini' if r['project']=='Amini' else 'CANNIER'
            b=float(r['budget'])
            pool[a,b,r['method']].append(int(r['tp']))
            if r['method']=='plan95':pool[a,b,'Oracle'].append(int(r['oracle']))
    for r in read('runs/probe_runs.csv'):
        if int(r['stream'])==-1 and r['method'].startswith('defer'):
            a='Amini' if r['project']=='Amini' else 'CANNIER'
            pool[a,float(r['budget']),r['method']].append(int(r['tp']))
    for name in ['runs/sensodat_runs.csv']+[f'records/scale/parts/{i}.csv' for i in range(10)]:
        for r in read(name):
            if int(r['kappa'])==5:pool['SensoDat',float(r['budget']),r['method']].append(int(r['tp']))
    for r in read('tables/unit_means_rev.csv'):
        m=r['method'];a=r['benchmark']
        if float(r['tau'])==.3 and (m in methods[-4:-1] or (a=='SensoDat' and m in ['APGAI','RerunK-10'])):
            pool[a,float(r['budget']),m].append(float(r['count']))
    for r in read('tables/archive_all30.csv'):
        if r['method'] in methods[-4:-1]:pool['CANNIER',float(r['budget']),r['method']]=[float(r['tp'])/30]
    for r in read('tables/T1_oracle_summary.csv'):
        if r['benchmark']=='SensoDat':pool['SensoDat',float(r['budget']),'Oracle']=[float(r['oracle_soft_count_mean'])]
    layout=[('CANNIER',b) for b in [.5,1,2,4]]+[(k,b) for k in ('Amini','SensoDat') for b in [.05,.1,.2]]
    vals=[[mean(pool[a,b,m])*(30 if a=='CANNIER' else 1) for a,b in layout] for m in methods]
    save('counts.csv',[dict(method=m,**{f'{a}-{b}':x for (a,b),x in zip(layout,v)}) for m,v in zip(methods,vals)])
    tex=(D/'paper/counts.tex').read_text(encoding='utf8')
    lines=[l for l in tex.splitlines() if l.count('&')==10 and not l.startswith('Policy')]
    assert len(lines)==16
    for m,line,v in zip(methods,lines,vals):
        for j,col in enumerate(line.split('&')[1:]):
            ref=float(re.search(r'[0-9]+\.[0-9]+',col)[0])
            close(v[j],ref,.005001 if 4<=j<=6 else .050001)
    pt=(D/'paper/routes.tex').read_text(encoding='utf8')
    for b in (.05,.1,.2):
        line=next(l for l in pt.splitlines() if l.startswith(str(round(100*b))+r'\%'))
        for col,m in zip(line.split('&')[1:6],['plan95','direct95','defer95','clean','stay']):
            close(by['base',b,m]['tp'],float(re.search(r'[0-9]+\.[0-9]+',col)[0]),.005001)
    out=[]
    for r in read('tables/figure2.csv'):
        a=r['dataset'];b=float(r['budget'])
        m='direct95' if r['control']=='Direct .95' else 'defer95'
        val=mean(pool[a,b,'plan95'])-mean(pool[a,b,m])
        close(val,float(r['diff']));out.append(dict(dataset=a,budget=b,control=m,diff=val))
    assert len(out)==20
    save('figure2.csv',out)
    print('Tables 2 and 3: 160 and 15 policy counts matched. Figure 2: 20 paired means matched.')
def main():
    OUT.mkdir(exist_ok=True)
    manifest=D/'SHA256SUMS'
    if manifest.exists():
        for line in manifest.read_text(encoding='utf8').splitlines():
            h,name=line.split('  ',1);assert digest(D/name)==h,name
        print('File checksums matched.')
    raw();b=routes();suites();live();tables(b)
    from extra.quick import main as check_extra
    check_extra()
    print('All quick checks passed. See generated/ for the recomputed values.')
if __name__=='__main__':main()

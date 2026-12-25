"""Standard-library integrity checks for the additional experiments."""
from pathlib import Path
import csv,json,math,statistics as st
from collections import Counter
D=Path(__file__).resolve().parents[1]
def get(p):
    with (D/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    def mean(rows,k):return st.mean(float(r[k]) for r in rows)
    def close(x,y):assert abs(x-y)<1.e-8,(x,y)
    p=[r for r in get('extra/results.csv') if float(r['budget'])==.1 and r['setting']=='all']
    q=[r for r in get('extra/simple_runs.csv') if float(r['budget'])==.1 and r['setting']=='base']
    assert len(p)==len(q)==384 and sum(int(r['events'])>0 for r in p)==381
    close(mean(p,'plan')-mean(p,'capped'),130/384)
    close(mean(p,'plan')-mean(q,'simple'),1/384)
    assert [sum(int(r[k])>=3 for r in q) for k in ('plan_on','simple_on')]==[276,279]
    z=[r for r in get('extra/on_policy.csv') if float(r['budget'])==.1]
    assert [sum(int(r[k]) for r in z) for k in ('reruns','slower_chosen')]==[13439,56]
    def key(r):return (r['project'],r['seed'],float(r['budget']),r['method'])
    ref={key(r):r for r in get('runs/full_runs.csv') if r['rule']=='orig'}
    tab=(D/'paper/component.tex').read_text(encoding='utf8')
    ag={}
    for file,fields in [('component',['tp','inter','postpass']),('panel',['five','ontime','cost5'])]:
        data=get('extra/'+file+'.csv')
        assert len(data)==len(set(map(key,data)))==14400
        assert max(int(r['max_n']) for r in data)==(2500 if file=='component' else 2000)
        if file=='component':
            assert all(r['tp']==r['crossed'] for r in data)
            a=[(r,ref[key(r)]) for r in data if r['method'] in ['plan95','planMean','plan50','RerunK-10']]
            assert len(a)==5760 and all(r['tp']==s['tp'] and r['steps']==s['n_exec'] for r,s in a)
        else:assert all(0<=float(r['five'])<=int(r['ontime']) for r in data)
        cells={}
        for r in data:cells.setdefault((r['method'],float(r['budget'])),[]).append(r)
        for (m,b),h in cells.items():
            assert len(h)==360 and set(Counter(r['project'] for r in h).values())=={12}
            for metric in fields:ag[m,b,metric]=mean(h,metric)
    for r in get('extra/paired.csv'):
        b=float(r['budget']);k=r['metric']
        close(ag[r['left'],b,k]-ag[r['right'],b,k],float(r['delta']))
    for m in ['plan95','plan50','planMean','direct95','defer95','progress','clean95','late','RerunK-10']:
        vals=[ag[m,b,f] for f in ('tp','five') for b in (.5,1.,2.,4.)]
        assert any(len(seg:=l.split(' & '))==9 and all(abs(float(z.rstrip('\\'))-v)<=.0050001 for z,v in zip(seg[1:],vals)) for l in tab.splitlines() if l and l[0]!='&' and 'Policy' not in l and l.count(' & ')==8)
    sessions=get('extra/online.csv');checks=get('extra/rechecks.csv')
    assert len(sessions)==24
    for k in range(1,9):
        pool=set()
        for r in [r for r in sessions if int(r['block'])==k]:
            log=get('records/online/'+str(k)+'_'+r['method']+'.csv')
            assert len(log)==int(r['actions']) and float(log[-1]['end'])>=20
            delivered=[x['target'] for x in log if int(x['hit']) and float(x['end'])<=20]
            assert delivered==r['targets'].split() and len(delivered)==int(r['ontime'])
            pool.update(delivered)
            for x in log:
                n=int(x['n']);s=int(x['s'])
                assert int(x['hit'])==int(s/n-math.sqrt(math.log(2*n*(n+1)/.05)/(2*n))>.30)
                assert float(x['start'])<20 and len(json.loads(x['trace']))==6
        log=get('records/online/'+str(k)+'_check.csv')
        assert Counter(r['target'] for r in log)=={i:5 for i in pool}
        for i in pool:
            q=[r for r in checks if int(r['block'])==k and r['target']==i]
            assert len(q)==1 and int(q[0]['failures'])==sum(int(r['y']) for r in log if r['target']==i)
    print('Table 5, premium constraint, 28,800 replay schedules, 24 online windows and follow-up blocks checked.')
if __name__=='__main__':main()

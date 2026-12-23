"""Rerun primary policies and compare to the frozen record. Only writes to generated/."""
from pathlib import Path
import sys,csv,math,itertools,subprocess
D=Path(__file__).resolve().parent
O=D/'generated';R=D/'records'
def execute(name):
    print('Running',name,flush=True)
    p=subprocess.run([sys.executable,'-B',str(D/'code'/name)],cwd=D,text=True,errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode:raise SystemExit(p.stdout)
def same(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10)
    except (ValueError,TypeError):return False
def match(rel):
    count=0
    with (R/rel).open(encoding='utf-8-sig',newline='') as a,(O/rel).open(encoding='utf-8-sig',newline='') as b:
        old=csv.DictReader(a);new=csv.DictReader(b)
        assert set(old.fieldnames)==set(new.fieldnames),(rel,old.fieldnames,new.fieldnames)
        for i,(r,s) in enumerate(itertools.zip_longest(old,new)):
            assert r is not None and s is not None,(rel,i)
            for k in r:
                if not same(r[k],s[k]):raise ValueError((rel,i,k,r[k],s[k]))
            count+=1
    return count
def main():
    if not __debug__:raise SystemExit('Use Python without -O.')
    allsteps=['routes','live','python','scale']
    args=sys.argv[1:];audit='--compare' in args
    args=[s for s in args if s!='--compare'] or allsteps
    if set(args)-set(allsteps):raise SystemExit('python replay.py [routes] [live] [python] [scale] [--compare]')
    O.mkdir(exist_ok=True)
    if 'routes' in args:
        if not audit:
            for file in ('driving.py','cost_check.py','probe.py','leave_route.py'):execute(file)
        for f in ['driving/runs.csv','routes/cost_invariance.csv','routes/first33.csv','routes/route33_costs.csv','routes/review_runs.csv','routes/review_summary.csv','routes/loo_runs.csv','routes/loo_summary.csv','routes/route_counts.csv']:
            print(f,match(f),'rows agree.')
    if 'live' in args:
        if not audit:execute('live_analysis.py')
        print('Measured schedules',match('live/schedules.csv'),'rows agree.')
    if 'python' in args:
        if not audit:
            for f in ['common.py','matched_gate.py','stress.py']:execute(f)
        for k in ['gate','prices']:
            count=sum(match(p.relative_to(R)) for p in (R/k/'parts').glob('*.csv'))
            assert count=={'gate':10512,'prices':57600}[k]
            print(k,count,'runs and',match(k+'/summary.csv'),'summary rows agree.')
    if 'scale' in args:
        if not audit:execute('scale.py')
        def key(r):return (int(r['split']),int(r['rep']),float(r['budget']),int(r['kappa']),r['method'])
        def read(f):
            with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
        expect=read(D/'runs/sensodat_runs.csv')
        for sid in range(10):expect+=read(R/f'scale/parts/{sid}.csv')
        lookup={key(r):r for r in expect}
        seen=set()
        for sid in range(10):
            for row in read(O/f'scale/parts/{sid}.csv'):
                k=key(row);seen.add(k)
                assert all(same(v,row[j]) for j,v in lookup[k].items()),k
        assert len(seen)==len(lookup)==1080
        print('Scale: 1,080 original and deferral runs agree.')
    print('Selected comparisons passed.')
if __name__=='__main__':main()

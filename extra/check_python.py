"""Same clean-history progress comparator on CANNIER, including fallback to Direct .95. Run python -B check_python.py."""
from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
code=here.parent/'code'
sys.path.insert(0,str(code))
os.environ['NUMBA_CACHE_DIR']=str(here.parent/'generated/extra/cache')
from common import *
here=OUT/"extra";here.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(here))
import probe_full_engine as original
# Copy the existing tree and tie implementation with one new index.
src=(code/'probe_full_engine.py').read_text(encoding='utf8')
assert src.count('    q=rates[n,s]')==1
(here/'progress_kernel.py').write_text(src.replace('    q=rates[n,s]','''    q=rates[n,s]
    if kind==0:
        if n==s:
            assert n<9
            return 1./((9-n)*c)
        # negative scores encode Direct .95 fallback only after all clean candidates retire
        return -c/q'''),encoding='utf8')
import progress_kernel as simple
assert next(t for t in range(1,2501) if boundary(2500)[t]<=t)==9
assert simple.simulate.py_func.__code__.co_code==original.simulate.py_func.__code__.co_code
h={(r['project'],int(r['seed']),float(r['budget'])):r for r in rows(ROOT/'runs/probe_runs.csv') if r['method']=='plan95' and r['project']!='Amini'}
assert len(h)==1440
table=np.zeros((2501,2501))
for t in range(2501):
    u=np.arange(t+1,dtype=float);table[t,:t+1]=betaincinv(u+1,t-u+1,.95)
engines=[m.Search() for m in [original,simple]]
for e in engines:e.rates['95']=table
out=[]
for p in PROJECTS:
    with np.load(DATA/'pools'/(p+'.npz')) as z:
        ids,c,F,B=z['item_id'],z['cost'],z['F'],float(z['B_pass'])
    for sd in SEEDS:
        raw=original.tape(p,sd,ids,F)
        for b in RATIOS:
            rec=dict(project=p,seed=sd,budget=b)
            for key,e in zip(('plan','simple'),engines):
                n,s,t,_,steps,used,fb,*_=e.evaluate(p,sd,ids,c,B,raw,b,'plan95')
                hit=t>0
                assert np.array_equal(hit,s>=boundary(2500)[n])
                if key=='plan':
                    r=h[p,sd,b]
                    assert int(r['steps'])==steps and set(r['ids'].split())==set(map(str,ids[hit]))
                rec[key]=int((hit&(F>750)).sum());rec[key+'_int']=int((hit&(F>750)&(F<2500)).sum())
                rec[key+'_fp']=int((hit&(F<=750)).sum());rec[key+'_fallback']=fb
            out.append(rec)
    print(p,len(out),flush=True)
save(here/'python_runs.csv',out)
summary=[]
for b in RATIOS:
    for suffix in ('','_int'):
        x=np.array([[r[k+suffix] for k in ['plan','simple']] for r in out if r['budget']==b]).reshape(30,12,2).mean(1)
        d=x[:,0]-x[:,1]
        lo,hi=np.quantile(d[np.random.default_rng(20261220).integers(30,size=(10000,30))].mean(1),[.025,.975])
        s=dict(budget=b,group=suffix or 'all',plan=x[:,0].mean(),simple=x[:,1].mean(),delta=d.mean(),lo=lo,hi=hi,wins=(d>0).sum(),ties=(d==0).sum(),losses=(d<0).sum(),loo_min=(d.sum()-d.max())/29,loo_max=(d.sum()-d.min())/29)
        summary.append(s);print(s)
save(here/'python_summary.csv',summary)

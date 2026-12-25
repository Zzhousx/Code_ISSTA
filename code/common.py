"""Shared inputs, evidence boundaries, and offline scoring utilities."""
from pathlib import Path
from functools import lru_cache
import csv, os, sys, math, zlib
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
# Some local Anaconda optional packages are empty namespace stubs.
for mod,attr in [('bottleneck','__version__'),('cffi','FFI'),('colorama','__version__')]:
    try:
        if not hasattr(__import__(mod),attr):sys.modules[mod]=None
    except ImportError:pass
import numpy as np
from scipy.special import betaincinv
from scipy.stats import hypergeom
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'data'
OLD=DATA
CLEAN=ROOT
OUT=ROOT/'generated'
RECORDS=ROOT/'records'
PROJECTS=sorted(f.stem for f in (OLD/'pools').glob('*.npz'))

SEEDS=range(2000,2012)
RATIOS=(.5,1.,2.,4.)
BASE=['plan95','direct95','plan50','direct50','planMean','directMean']
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)
    tmp.replace(path)

def rng_for(project,seed,index):
    return np.random.default_rng(np.random.SeedSequence([seed,zlib.crc32(project.encode()),index,731]))
def sequence(project,seed,item,f):
    y=np.zeros(2500,dtype=np.int8)
    if f:
        y[:f]=1
        if f<2500:np.random.default_rng(np.random.SeedSequence([seed,zlib.crc32(project.encode()),int(item)])).shuffle(y)
    return y

@lru_cache(None)
def boundary(N,rule='orig',tau=.30,delta=.05):
    t=np.arange(1,N+1)
    a=np.sqrt(np.log(2.*t*(t+1)/delta)/(2*t))
    if rule=='hyper':
        k=int(math.floor(tau*N+1e-10))
        levels=delta/(2*t*(t+1))
        lo=np.zeros(N,np.int64); hi=np.minimum(k,t)+1
        while np.any(lo+1<hi):
            m=(lo+hi)//2
            ok=hypergeom.sf(m-1,N,k,t)<=levels
            hi=np.where(ok,m,hi);lo=np.where(ok,lo,m)
        # Impossible cutoffs (t+1) cannot trigger a confirmation.
        assert np.all(hypergeom.sf(hi-1,N,k,t)<=levels)
        assert np.all(hypergeom.sf(hi-2,N,k,t)>levels)
        req=hi
    else:
        req=np.floor(t*(a+tau)).astype(np.int64)+1
        req-=(req-1)/t-a>tau
        req+=req/t-a<=tau
        assert np.all(req/t-a>tau) and np.all((req-1)/t-a<=tau)
    return np.r_[1,req].astype('int32')

def first(y,req):
    v=np.flatnonzero(np.cumsum(y)>=req[1:])
    return int(v[0]+1) if len(v) else 0

def oracle(plans,B):
    """True-positive soft-budget optimum. Last job need only start its final run."""
    if B<=0 or not plans:return 0
    items=sorted(plans)
    best=0
    for i,(ci,li) in enumerate(items):
        remain=B-(ci-li)
        if remain<=max(1e-10,1e-12*B):continue
        cnt=1
        for j,(cj,_) in enumerate(items):
            if j==i:continue
            if cj>=remain-max(1e-10,1e-12*B):break
            remain-=cj;cnt+=1
        best=max(best,cnt)
    return best

def build_tables():
    out=OUT/'cache'
    out.mkdir(exist_ok=True,parents=True)
    for name,rho in [('95',.95),('50',.5),('Mean',None)]:
        file=out/('rates'+name+'.npy')
        if file.exists():continue
        table=np.zeros((2501,2501),dtype=np.float64)
        for n in range(2501):
            s=np.arange(n+1,dtype=float)
            table[n,:n+1]=(s+1)/(n+2) if rho is None else betaincinv(s+1,n-s+1,rho)
        assert np.isfinite(table).all()
        with file.with_suffix('.part').open('wb') as f:np.save(f,table)
        file.with_suffix('.part').replace(file)
        print('Prepared Beta rates',name,flush=True)
if __name__=='__main__':
    build_tables()
    for n in (9,10,19,20,2499,2500):
        for rule in ['orig','hyper']:
            req=boundary(n,rule);print(n,rule,int(req[-1]),'earliest',next((j for j,r in enumerate(req) if r<=j),None))

"""Matched component analysis, plus disjoint five-run validation on reconstructed orders."""
import sys,os
from pathlib import Path
base=Path(__file__).resolve().parents[1]
out=base/'generated/extra';out.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(base/'code'),str(out)]
os.environ['NUMBA_CACHE_DIR']=str(out/'cache')
from common import *
import probe_full_engine as orig
from probe_small_engine import projection,rate
assert [projection(i,i,rate(i,i,'95'),.3,.05,'orig',0) for i in range(9)]==[10,8,7,6,5,4,3,2,1]
src=(base/'code/probe_full_engine.py').read_text(encoding='utf8')
def change(a,b):
    global src
    assert src.count(a)==1
    src=src.replace(a,b)
change('    q=rates[n,s]', '''    q=rates[n,s]
    if kind in (4,5):
        if n==s:
            assert n<9
            return 1./((9-n+int(n==0 and kind==5))*c)
        return -c/q
    if kind==6:kind=0''')
change('rng,defer):','rng,defer,limit):')
change('    K=len(prices)','    K=len(prices); clean=K')
change('        n[i]+=1;s[i]+=y','''        restore=False
        if kind==6 and n[i]==s[i] and (not y or n[i]==8):
            clean-=1;restore=clean==0
        n[i]+=1;s[i]+=y''')
change('elif n[i]==2500 or','elif n[i]==limit or (kind==6 and clean>0 and n[i]>s[i]) or')
change('n[j]<2500','n[j]<limit')
change('    return n,s,reached','''        if restore:
            for j in range(K):
                if n[j]>s[j] and reached[j]==0 and n[j]<limit:
                    val[j]=score(n[j],s[j],(fc[j]+pc[j])/n[j],fc[j],pc[j],c0,rates,kind,mc,cap,width,req,integer)
                    adjust(tree,val,runner,base,j)
    return n,s,reached''')
change("method,rule='orig'):","method,rule='orig',limit=2500):")
change('        return simulate(*raw','''        if method=='plan95':kind=self.variant
        return simulate(*raw''')
change('kind,kind>=2 or','kind,kind in (2,3) or')
change('RATIOS.index(b)),defer)','RATIOS.index(b)),defer,limit)')
src=src.replace('kind==0 and mx','kind in (0,4,5,6) and mx').replace('fallback=kind==0','fallback=kind in (0,4,5,6)')
(out/'matched.py').write_text(src,encoding='utf8')
import matched
archive={(r['project'],int(r['seed']),float(r['budget']),r['method']):r for r in rows(ROOT/'runs/probe_runs.csv') if r['project']!='Amini'}
progress={(r['project'],int(r['seed']),float(r['budget'])):r for r in rows(base/'extra/python_runs.csv')}
e=matched.Search()
for q in ['95','Mean','50']:
    a=np.zeros((2501,2501))
    for n in range(2501):
        s=np.arange(n+1,dtype=float)
        a[n,:n+1]=(s+1)/(n+2) if q=='Mean' else betaincinv(s+1,n-s+1,int(q)/100)
    e.rates[q]=a
trial=[];hold=[]
for p in PROJECTS:
    with np.load(DATA/'pools'/(p+'.npz')) as z:
        ids,c,F,B=z['item_id'],z['cost'],z['F'],float(z['B_pass'])
    assert len(ids)>20
    for sd in SEEDS:
        raw=orig.tape(p,sd,ids,F)
        for b in RATIOS:
            for limit,ls in [(2500,trial),(2000,hold)]:
                for m in ['direct95','defer95','progress','clean95','late','planOne','plan95','planMean','plan50','RerunK-10']:
                    e.variant={'progress':4,'clean95':5,'late':6}.get(m,0)
                    n,s,t,_,steps,used,fb,*_=e.evaluate(p,sd,ids,c,B,raw,b,'plan95' if e.variant else m,limit=limit)
                    hit=t>0
                    assert n.max()<=limit and np.array_equal(hit,s>=boundary(2500)[n])
                    r=dict(project=p,seed=sd,budget=b,method=m,steps=steps,used=used,crossed=hit.sum(),ontime=((t>0)&(t<=B*b)).sum(),postpass=(hit&(s<n)).sum(),max_n=n.max())
                    if limit==2500:
                        if (p,sd,b,m) in archive:
                            h=archive[p,sd,b,m]
                            assert int(h['steps'])==steps and set(h['ids'].split())==set(map(str,ids[hit])),(p,sd,b,m)
                        r.update(tp=(hit&(F>750)).sum(),inter=(hit&(F>750)&(F<2500)).sum())
                        if m=='progress':assert int(progress[p,sd,b]['simple'])==r['tp']
                    else:
                        ok=(t>0)&(t<=B*b)
                        panel=raw[0][raw[1][ok],2000:].reshape(ok.sum(),100,5)
                        r.update(five=panel.all(2).sum()/100,anyfail=panel.any(2).sum()/100,firstfive=panel[:,0,:].all(1).sum(),cost5=5*c[ok].sum()/B)
                    ls.append(r)
    print(p,len(trial),flush=True)
for name,ls,metrics in [('component',trial,['tp','inter','postpass']),('panel',hold,['ontime','five','anyfail','firstfive','cost5'])]:
    save(out/(name+'.csv'),ls)
    summary=[]
    for b in RATIOS:
        for metric in metrics:
            def val(m):return np.array([r[metric] for r in ls if r['method']==m and r['budget']==b]).reshape(30,12).mean(1)
            for m in sorted(set(r['method'] for r in ls)):
                d=val('plan95')-val(m)
                lo,hi=np.quantile(d[np.random.default_rng(20261220).integers(30,size=(10000,30))].mean(1),[.025,.975])
                summary.append(dict(budget=b,metric=metric,method=m,avg=val(m).mean(),delta=d.mean(),lo=lo,hi=hi,w=(d>0).sum(),tie=(d==0).sum(),loss=(d<0).sum()))
    save(out/(name+'_summary.csv'),summary)

from common import *
from probe_small_engine import projection
from stages import stages
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import beta
import hashlib,time
import fixed as E
S=E
DEST=OUT/"scale"
class Selector:
    def __init__(self,method,cap,initial):
        self.method=method;self.cold=initial;self.cap=cap
        self.key=method.replace('plan','').replace('direct','')
        self.plan=method.startswith('plan')
        self.n_fallback=0;self.ids=[]
    def init(self,a,rng):
        self.alive=np.ones(a.K,bool);self.score=self.cold.copy()
        self.backup=a.q_arr()/a.gs.mean_overall
        if self.method=='SH':
            self.pick=stages(self.alive,self.backup,rng,[0])
        elif not self.plan:self.score+=rng.random(a.K)*1e-12
    def select(self,a,st,rng):
        if self.method=='SH':return next(self.pick,-1)
        score=self.score;mx=score.max()
        if mx==-np.inf:return -1
        if self.plan and mx==0.:
            score=self.backup;mx=score.max();self.n_fallback+=1
        ties=np.flatnonzero(score>=mx-1.e-12)
        return int(ties[rng.integers(len(ties))])
    def update(self,a,i,st):
        if a.confirmed[i]:
            self.ids.append(i);self.alive[i]=False;self.score[i]=self.backup[i]=-np.inf
            return
        t=int(a.n[i]);s=int(a.s[i]);x=a.post_a[i];y=a.post_b[i];c=E._mean_cost(a,i)
        self.backup[i]=(x/(x+y))/c
        if self.method=='SH':return
        q=x/(x+y) if self.key=='Mean' else float(betaincinv(x,y,int(self.key)/100.))
        if self.plan:
            m=projection(t,s,q,.3,.05,'orig',0)
            self.score[i]=1./(m*c) if m<=self.cap else 0.
        else:self.score[i]=q/c

class Defer(Selector):
    def select(self,a,st,rng):
        if not np.any(a.n==0):return super().select(a,st,rng)
        score=self.score.copy()
        score[(a.n>0)&(a.s==0)]=-np.inf
        ids=np.flatnonzero(score>=score.max()-1.e-12)
        i=int(ids[rng.integers(len(ids))])
        assert a.n[i]==0 or a.s[i]>0
        return i

def job(sid,smoke=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    data=S.make_splits();sp=data['splits'][sid]
    X,y,dur=data['X'],data['y'],data['dur']
    train=np.array(sp['train']);target=np.array(sp['target'])
    yt,dt=y[target],dur[target];ytr,dtr=y[train],dur[train]
    assert len(target)==12135 and yt.sum()==4322 and len(set(train)&set(target))==0
    gs=E.GS(dtr[ytr==1].mean(),dtr[ytr==0].mean(),dtr.mean())
    clf=HistGradientBoostingClassifier(random_state=sp['split_seed'],max_iter=200)
    clf.fit(X[train],ytr)
    scores=clf.predict_proba(X[target])[:,1]
    digest=hashlib.sha256(scores.tobytes()).hexdigest()
    def draw(i,rng):return int(yt[i]),float(dt[i])
    out=[]
    for b in ([.10] if smoke else [.05,.10,.20]):
        B=float(dt.sum())*b;cap=E.m_cap_from_budget(B,gs)
        t=np.arange(1,cap+1,dtype=float)
        neg=-(.30+np.sqrt(np.log(2*t*(t+1)/.05)/(2*t)))
        for kappa in ([5] if b!=.10 or smoke else [5,0,1,10]):
            x=1.+kappa*scores;y0=1.+kappa*(1.-scores)
            for method in (BASE+['SH','defer95','defer50','deferMean'] if kappa==5 else ['plan95','direct95']):
                key=method.replace('defer','').replace('plan','').replace('direct','')
                q=x/(x+y0) if key in ['Mean','SH'] else beta.ppf(int(key)/100.,x,y0)
                if method.startswith('plan'):
                    m=np.searchsorted(neg,-q,side='right')+1
                    init=np.where(m<=cap,1./(m*gs.mean_overall),0.)
                else:init=q/gs.mean_overall
                for rep in range(1 if smoke else 3):
                    seed=sp['split_seed']*1000+rep*17+int(b*1000)
                    sel=Defer(method.replace('defer','direct'),cap,init) if method.startswith('defer') else Selector(method,cap,init)
                    r=E.run_task(len(target),draw,yt==1,B,scores,gs,.3,sel,np.random.default_rng(seed),kappa=kappa)
                    assert not r['fp'] and len(set(sel.ids))==r['tp']
                    out.append(dict(split=sid,rep=rep,seed=seed,budget=b,kappa=kappa,method=method,
                        prior_sha256=digest,positive=int(yt.sum()),tp=r['tp'],fp=r['fp'],n_exec=r['executions'],
                        B=B,used=r['time_used'],fallback_steps=r['n_fallback'],ids=' '.join(map(str,target[sel.ids]))))
    if not smoke:save(DEST/'parts'/f'{sid}.csv',out)
    return out


def main():
    refs=rows(ROOT/'runs/sensodat_runs.csv')
    for sid in range(10):refs.extend(rows(RECORDS/f'scale/parts/{sid}.csv'))
    def key(r):return int(r['split']),float(r['budget']),int(r['kappa']),int(r['rep']),r['method']
    expected={key(r):r for r in refs}
    assert len(expected)==1080
    n=0
    with ProcessPoolExecutor(max_workers=3) as pool:
        for data in pool.map(job,range(10)):
            for r in data:
                h=expected[key(r)]
                for k in ['prior_sha256','seed','ids','tp','fp','n_exec']:
                    assert h[k]==str(r[k]),(key(r),k)
                assert math.isclose(r['used'],float(h['used']),rel_tol=1.e-10)
                n+=1
            print('Matched fit',data[0]['split'],flush=True)
    assert n==len(expected)
    print('All',n,'fixed-outcome controls reproduced.')
if __name__=='__main__':main()

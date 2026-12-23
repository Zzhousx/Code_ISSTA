"""CANNIER full-pool kernel. Online inputs are single outcomes and paid durations.
Only the environment indexes the frozen tape. References and oracle are scored later.
"""
from common import *
from numba import njit

@njit(cache=True)
def work(n,s,q,width,req,integer):
    if integer:
        for m in range(1,len(req)-n):
            if s+m*q>=req[n+m]:return m
        return 10000001
    if q<=.30:return 10000001
    # Strict projected crossing forms a suffix (Proposition 3.1).
    lo=0;hi=1;limit=len(width)-1-n
    while hi<limit and (s+hi*q)/(n+hi)-width[n+hi]<=.30:
        lo=hi; hi=min(2*hi,limit)
    if (s+hi*q)/(n+hi)-width[n+hi]<=.30:return 10000001
    while hi-lo>1:
        m=(hi+lo)//2
        if (s+m*q)/(n+m)-width[n+m]>.30:hi=m
        else:lo=m
    return hi

@njit(cache=True)
def score(n,s,c,fc,pc,c0,rates,kind,mc,cap,width,req,integer):
    # A nonnegative score is primary. A plan that cannot reach the horizon
    # receives a negative encoding of the reciprocal fallback score.
    q=rates[n,s]
    if kind==0:
        m=mc[n,s]
        if m<0:
            m=work(n,s,q,width,req,integer);mc[n,s]=m
        if m>cap:return -c/((s+1.)/(n+2.))
        return 1./(m*c)
    if kind==2:
        if n==0:return 1e100
        u=(s+1.)/(n+2.)
        mean=u*(fc/s if s>0 else c0)+(1.-u)*(pc/(n-s) if n>s else c0)
        return np.sqrt(n)*(s/n-.30)/mean
    return q/c

@njit(cache=True)
def adjust(tree,val,runner,base,i):
    # One leaf per observed test, plus a bucket for all identical cold arms.
    j=base+i
    tree[j]=i
    j//=2
    while j:
        l=tree[j*2];r=tree[j*2+1]
        if val[l]>=val[r]:
            tree[j]=l;runner[j]=max(runner[2*j],val[r])
        else:
            tree[j]=r;runner[j]=max(runner[2*j+1],val[l])
        j//=2

@njit(cache=True)
def simulate(ys,map_ix,prices,c0,B,cap,req,width,rates,mc,kind,ordered,integer,rng,defer):
    # kind 0 plan, 1 direct, 2 cost-adjusted APGAI, 3 RerunK-10
    K=len(prices)
    base=1
    while base<K+1:base*=2
    tree=np.full(2*base,K+1,np.int64)
    runner=np.full(2*base,-np.inf)
    val=np.full(K+2,-np.inf)
    cold=np.arange(K); left=K
    val[K]=score(0,0,c0,0.,0.,c0,rates,kind,mc,cap,width,req,integer)
    adjust(tree,val,runner,base,K)
    n=np.zeros(K,np.int32);s=n.copy();fc=np.zeros(K);pc=fc.copy()
    reached=np.zeros(K);paused=np.zeros(K,np.int32)
    touched=np.zeros(K,np.int8)
    used=0.;steps=0;fb=0;ft=0.;ties=0;focus=-1;rem=0;over=False
    while used<B:
        if focus>=0 and rem>0 and val[focus]>-np.inf:
            i=focus
        else:
            focus=-1
            i=tree[1]
            if i==K+1 or val[i]==-np.inf:break
            chosen=-1
            mx=val[i]; nxt=runner[1]
            if kind==0 and mx<0:
                tied=nxt>-np.inf and -1./nxt>=-1./mx-1e-12
            else:tied=nxt>=mx-1e-12
            if tied:
                ties+=1
                # Costs are distinct. This path also covers numeric near ties.
                count=0;items=np.empty(K+1,np.int64)
                for j in range(K+1):
                    if val[j]==-np.inf:continue
                    ok=val[j]>=mx-1e-12
                    if kind==0 and mx<0:ok=-1./val[j]>=-1./mx-1e-12
                    if ok:items[count]=j;count+=1
                pick=rng.integers(0,count+(left-1 if val[K]>-np.inf and items[count-1]==K else 0))
                if pick>=count-1 and items[count-1]==K:
                    chosen=pick-count+1;i=K
                else:i=items[pick]
            if i==K:
                pos=chosen if chosen>=0 else rng.integers(0,left)
                i=cold[pos];left-=1
                if ordered:
                    for t in range(pos,left):cold[t]=cold[t+1]
                else:cold[pos]=cold[left]
                if left==0:
                    val[K]=-np.inf
                    adjust(tree,val,runner,base,K)
                    if defer:
                        for j in range(K):
                            if n[j]>0 and n[j]<2500 and s[j]==0:
                                val[j]=score(n[j],0,pc[j]/n[j],0.,pc[j],c0,rates,kind,mc,cap,width,req,integer)
                                adjust(tree,val,runner,base,j)
        if defer and left>0:assert n[i]==0 or s[i]>0
        fallback=kind==0 and (val[i] if n[i]>0 else score(0,0,c0,0.,0.,c0,rates,kind,mc,cap,width,req,integer))<0
        # A single observation is revealed only after the decision.
        cost=prices[i]; y=ys[map_ix[i],n[i]]
        used+=cost; steps+=1
        if fallback:fb+=1;ft+=cost;paused[i]+=1
        n[i]+=1;s[i]+=y
        if y:fc[i]+=cost
        else:pc[i]+=cost
        if kind==3:
            if focus==i:rem-=1
            elif s[i] and not touched[i]:
                focus=i;rem=10;touched[i]=1
        if s[i]>=req[n[i]]:
            reached[i]=used;val[i]=-np.inf
            if used>B:over=True
        elif n[i]==2500 or (defer and left>0 and s[i]==0):val[i]=-np.inf
        else:val[i]=score(n[i],s[i],(fc[i]+pc[i])/n[i],fc[i],pc[i],c0,rates,kind,mc,cap,width,req,integer)
        adjust(tree,val,runner,base,i)
    return n,s,reached,paused,steps,used,fb,ft,ties,over

def tape(name,seed,ids,F):
    # Compression of all-zero rows affects only storage.
    nz=np.flatnonzero(F)
    data=np.zeros((len(nz)+1,2500),np.int8);ix=np.zeros(len(ids),np.int64)
    for j,i in enumerate(nz,1):
        data[j]=sequence(name,seed,ids[i],F[i]);ix[i]=j
    return data,ix

class Search:
    def __init__(self):
        self.rates={}
        self.mc={}
        x=np.arange(1,60001,dtype=float)
        self.width=np.r_[np.inf,np.sqrt(np.log(2.*x*(x+1)/.05)/(2*x))]
    def evaluate(self,name,seed,ids,c,passcost,raw,b,method,rule='orig'):
        defer=method.startswith('defer')
        if defer:method='plan95' if method=='deferPlan95' else method.replace('defer','direct')
        rate=method.replace('plan','').replace('direct','')
        kind=0 if method.startswith('plan') else 1
        if method in ['APGAI','RerunK-10']:
            rate='Mean';kind=2 if method=='APGAI' else 3
        if rate=='One' and rate not in self.rates:
            self.rates[rate]=np.ones((2501,2501),dtype=float)
        if rate not in self.rates:self.rates[rate]=np.load(OUT/'cache'/('rates'+rate+'.npy'),mmap_mode='r')
        if (rule,rate) not in self.mc:self.mc[rule,rate]=np.full((2501,2501),-1,np.int32)
        c0=c.mean();B=float(passcost*b)
        cap=int(math.ceil(B/c0)+1) if rule=='orig' else 2500
        return simulate(*raw,c,c0,B,cap,boundary(2500,rule),self.width,self.rates[rate],self.mc[rule,rate],kind,kind>=2 or method=='directMean',rule!='orig',rng_for(name,seed,RATIOS.index(b)),defer)
